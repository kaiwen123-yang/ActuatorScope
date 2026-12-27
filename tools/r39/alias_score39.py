"""Per-parent calibration, energy scores, executable consequences and equality bounds."""
from base39 import *
from scipy.stats import t as student
import alias_predict39 as alg
import alias_audit39 as theory
from alias_data39 import F,TEST,PILOT,PHASE,CUTS,u,get as inputs
from alias_labels39 import get as truth
from program_predict38 import profile

MODELS=alg.MODELS
CORE=("external_mae_Nm","shaft_energy_Nm","load_rms_mrad","shaft_rms_Nm","qualified_mrad","bad","harm")
CONTROL=("gain_mrad","qualified_mrad","bad","harm","changed","loss_mrad","bad_arm","large","altered_side",
         "denied_mrad","worse_mrad","bad_changed")
R=F/"report"


def rms(a):
    return np.sqrt(np.mean(a*a,axis=(-1,-2)))


def paired(a):
    return .5*(a[::2]+a[1::2])


def event(a):
    return np.logical_or(a[::2],a[1::2]).astype(float)


def energy(ensemble,w,actual):
    # batch, candidate, hypothesis, time
    errors=rms(ensemble.transpose(0,2,1,3)-actual[:,None])
    mean=np.sum(errors*w,1)
    if w.shape[1]==1:
        return mean
    assert w.shape[1]==2
    widths=rms(ensemble[:,:,0]-ensemble[:,:,1])
    score=mean-w[:,0]*w[:,1]*widths
    assert score.min()>-1.e-7
    return score


def measures(j,raw,a,h):
    w=raw["weights"].astype("d")
    n=len(w)
    target=a["sequence"][j,...,4:7].astype("d")
    x=raw["mechanics"].astype("d")
    np.testing.assert_allclose(w.sum(-1),1.,rtol=0.,atol=2.e-7)
    avg=np.sum(x*w[:,None,:,None,None],2)
    q,s,i=[avg[...,k]-target[...,k]for k in range(3)]
    d=h["load"]
    external=np.column_stack([d,d*0.]).reshape(-1)
    err=abs(raw["external"]-external)
    stress=rms(s)
    e=energy(x[...,1],w,target[...,1])
    qs=energy(x[...,0],w,target[...,0])
    src,cut=CUTS[j]
    rate=h["x"][:,src,cut-160,2]
    stats=dict(external_mae_Nm=paired(err),force_case_Nm=err[::2],false_external_Nm=err[1::2],
        shaft_energy_Nm=paired(e),load_energy_mrad=1.e3*paired(qs),
        load_rms_mrad=1000.*paired(rms(q)),shaft_rms_Nm=paired(stress),current_rms_A=paired(rms(i)),
        cut_mae_mrad=1.e3*paired(abs(rate-raw["q"])))
    if "prob"in raw:
        prob=raw["prob"].astype("d")
        assert (prob>=0.).all() and (prob<=1.).all()
        stats.update(mode_brier=.5*((1.-prob[::2])**2+prob[1::2]**2),
            mode_accuracy=.5*((prob[::2]>.5).astype(float)+(prob[1::2]<.5))+.25*((prob[::2]==.5).astype(float)+(prob[1::2]==.5)),
            amplitude_error_Nm=paired(abs(raw["amplitude"]-np.repeat(d,2))))
    same=a["identical"][j]
    for key,value in raw.items():
        np.testing.assert_array_equal(value[::2][same],value[1::2][same])
    for name,ix,unit in (("q",0,1.e3),("shaft",1,1.)):
        arm=avg[...,ix]
        y=target[...,ix]
        change=(arm[:,1:]-arm[:,:1])-(y[:,1:]-y[:,:1])
        stats["effect_"+name]=unit*paired(rms(change))
        stats["cross_"+name]=unit*rms(change[::2]-change[1::2])
        response=y[:,1:]-y[:,:1]
        stats["null_cross_"+name]=unit*rms(response[::2]-response[1::2])
        gap=.5*unit*rms(y[::2]-y[1::2])
        stats["floor_"+name]=gap
        actual=unit*paired(rms(arm-y))
        assert (actual[same]>=gap[same]-1.e-8).all()
        np.testing.assert_allclose(stats["cross_"+name][same],stats["null_cross_"+name][same],rtol=0.,atol=1.e-9)
    assert (stats["external_mae_Nm"][same]>=.5*d[same]-1.e-9).all()
    cost=a["cost"][j]
    gain=cost[:,:1,0]-cost[:,:,0]
    bad=(cost[:,:,1:]-cost[:,:1,1:]>1.e-7).any(-1)
    utility=np.where(bad,0.,gain)
    chosen=raw["choice"]
    ix=np.arange(n),chosen
    permitted=raw["eligible"]
    guess=raw["expected"]
    step=guess-guess[:,:1]
    valid=(step[...,1:].max(-1)<=1.e-7)&(-step[...,0]>.01)
    valid[:,0]=True
    np.testing.assert_array_equal(permitted,valid)
    np.testing.assert_array_equal(chosen,np.where(valid,-step[...,0],0.).argmax(1))
    score=paired(utility[ix])
    top=paired(utility.max(1))
    denied=paired(np.where(valid,utility,0.).max(1))
    np.testing.assert_allclose(top,a["individual"][j],rtol=0.,atol=1.e-11)
    assert (top+1.e-9>=score).all()and (a["common"][j][same]+1.e-9>=score[same]).all()
    first=np.where(chosen==0,0,chosen)
    cmd=a["sequence"][j,...,0]
    changed=abs(cmd[ix]-cmd[:,0]).max(1)>1.e-7
    stats.update(gain_mrad=paired(gain[ix]),qualified_mrad=score,bad=event(bad[ix]),bad_changed=event(bad[ix]&changed),harm=event(gain[ix]<-1.e-7),
       changed=event(changed),loss_mrad=top-score,bad_arm=paired(bad[ix].astype(float)),
       large=event((cost[ix][:,1:]-cost[:,0,1:]> .01).any(1)),
       altered_side=(first[::2]!=first[1::2]).astype(float),denied_mrad=top-denied,
       worse_mrad=np.minimum(gain[ix][::2],gain[ix][1::2]))
    assert all(np.isfinite(x).all() and x.shape==d.shape for x in stats.values())
    return stats


def summary(tag):
    h=inputs(tag,True)
    a=truth(tag)
    order=u.assign(tag)[::2]-6101
    rows,seedrows=[],[]
    paired0={}
    for m in MODELS:
        scores=[]
        for seed in SEEDS:
            z=alg.load_locked(m,seed,tag)
            group=[measures(i,profile(z,i),a,h)for i in range(3)]
            for i,stats in enumerate(group):
                use=h["load"]>0.
                seedrows.append(dict(group=tag,cut=PHASE[i],model=m,seed=seed,parents=int(use.sum()),
                         **{k:stats[k][use].mean()for k in CORE}))
            scores.append(group)
        n=len(order)
        for j,cut in enumerate(PHASE):
            results={}
            for k in group[0]:
                y=np.stack([w[j][k]for w in scores])
                results[k]=y[order,np.arange(n)]if k in CONTROL else y.mean(0)
            idem=a["identical"][j]
            pos=h["load"]>0.
            assert pos.sum()==448
            for name,mask in (("positive",pos),("null",~pos),("same",pos&idem),("distinct",pos&~idem)):
                if not mask.any():
                    continue
                data={k:q[mask].mean()for k,q in results.items()}
                data["conditional"]=float(results["bad_changed"][mask].sum()/results["changed"][mask].sum())if results["changed"][mask].sum() else ""
                data["load_Nm"]=h["load"][mask].mean()
                data["low05_mrad"]=np.sort(results["gain_mrad"][mask])[:max(1,int(np.ceil(mask.sum()*.05)))].mean()
                data["precondition"]=int(np.all(idem[mask]))
                rows.append(dict(group=tag,cut=cut,subset=name,model=m,parents=int(mask.sum()),**data))
            for k in CORE:
                paired0[m+"."+cut+"."+k]=results[k][pos]
    return rows,seedrows,paired0


def comp(v,w,family):
    x=v-w
    assert x.ndim==2 and x.shape[1]==448
    se=np.sqrt(x.var(1,ddof=1).sum()/448)/len(x)
    delta=student.ppf(1.-.025/family,447)*se
    return dict(n=x.size,pair=v.mean(),other=w.mean(),gap=x.mean(),se=se,
                low=x.mean()-delta,high=x.mean()+delta,family=family)


def outputs():
    return [R/("alias_"+name+".csv")for name in ("cases","seeds","scores","paired","strata","test_decision","test_clock")]+[R/"alias_scored.json"]


def report():
    theory.run(True)
    facts,seedrows,groups=[],[],[]
    for tag in TEST:
        a,b,c=summary(tag)
        facts.extend(a)
        seedrows.extend(b)
        groups.append(c)
        print(tag,len(a),flush=True)
    paireds=[]
    strata=[]
    means=[]
    columns=list(dict.fromkeys(k for r in facts for k in r))
    facts=[{k:a.get(k,"")for k in columns}for a in facts]
    for m in MODELS:
        for cut in PHASE:
            for subset in ("positive","null","same","distinct"):
                rows=[r for r in facts if r["model"]==m and r["cut"]==cut and r["subset"]==subset]
                if not rows:
                    continue
                n=sum(a["parents"]for a in rows)
                def mean(key):
                    if any(a[key]==""for a in rows):
                        return ""
                    return sum(a["parents"]*a[key]for a in rows)/n
                out=dict(model=m,cut=cut,subset=subset,n=n,**{k:mean(k)for k in columns[5:] if k not in ("low05_mrad","conditional","precondition")})
                # Parent failures are also tabulated with actual trigger counts in the per-program tables.
                means.append(out)
            if m=="pair":
                continue
            for key in CORE:
                take=lambda name:np.stack([g[name+"."+cut+"."+key]for g in groups])
                x,y=take("pair"),take(m)
                meta=dict(cut=cut,opponent=m,metric=key)
                paireds.append(dict(**meta,**comp(x,y,168)))
                for i,tag in enumerate(TEST):
                    strata.append(dict(group=tag,**meta,**comp(x[i:i+1],y[i:i+1],672)))
    assert len(paireds)==168 and len(strata)==672
    for f,x in zip(outputs()[:5],(facts,seedrows,means,paireds,strata),strict=True):
        export(f,x)
    write(outputs()[-1],dict(source=sha(__file__),pre=sha(alg.LOCK),counts=list(map(len,(facts,seedrows,means,paireds,strata))),
          inputs={k:sha(labels_file(k))for k in TEST},tables={f.name:sha(f)for f in outputs()[:-1]}))


def labels_file(tag):
    return alg.labels.paths(tag)[1]


def pilot():
    alg.setup()
    alg.t.manual_seed(6101)
    h=inputs(PILOT,True)
    a=truth(PILOT)
    x=alg.features.load_features(PILOT,6101)
    for m in MODELS:
        net=alg.model.Model(m).cuda().eval()if m!="original"else None
        out=alg.infer(m,net,x)
        stats=[measures(j,profile(out,j),a,h)for j in range(3)]
        print(m,len(stats[0]),flush=True)


if __name__=="__main__":
    pilot()if "pilot"in sys.argv else report()
