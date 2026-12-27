"""Score the deployable mean, the conditional branches and actual commands separately."""
from base39 import *
from collections import defaultdict
from scipy.stats import t as student
import branch_predict39 as pred
import branch_truth39 as lab
import branch_data39 as d
from branch_data39 import TEST,PILOT,PHASE,ROOT,SPEC,K,TIER,u
from branch_predict39 import OPTIONS
from alias_score39 import energy
from alias_labels39 import sim

R=ROOT/"report"
CONTROL=("qualified_mrad","gain_mrad","bad","harm","changed","large","bad_changed","denied_mrad",
         "regret_mrad","arm_bad","different_actions","worse_arm_mrad")
CORE=("external_mae_Nm","shaft_energy_Nm","angle_mrad","shaft_Nm","interaction_shaft_Nm",
      "qualified_mrad","gain_mrad","bad","harm")
CONDITIONAL=("given_shaft_Nm","given_angle_mrad")
ALT=("mixed","individual","nodiff","static","outside","pair")
assert (len(OPTIONS)-1)*len(PHASE)*len(CORE)==378 and len(ALT)*len(CONDITIONAL)*2==24


def source():
    return {**pred.source(),**lab.source(),**signed(__file__,SRC/"alias_score39.py")}


def summarize(a):
    return .5*(a[::2].astype("d")+a[1::2])


def event(a):
    return (a[::2]|a[1::2]).astype("d")


def rms(a):
    return np.sqrt(np.mean(a*a,axis=(-1,-2)))


def judge(v,table,plant):
    eq=table["equal"]
    for x in v.values():
        np.testing.assert_array_equal(x[::2][eq],x[1::2][eq])
    active=table["orders"]
    raw=v["motion"].astype("d")
    y=table["physical"].astype("d")
    mass=v["weights"].astype("d")
    np.testing.assert_allclose(mass.sum(-1),1.,atol=2.e-7,rtol=0.)
    estimate=np.einsum("bkwtc,bw->bktc",raw,mass)
    hidden=plant["params"]
    external=abs(hidden[:,23])*hidden[:,31]
    err=abs(v["external"]-external)
    a,s,i=(estimate-y).transpose(3,0,1,2)
    result=dict(external_mae_Nm=summarize(err),external_high_Nm=err[::2],external_low_Nm=err[1::2],
         angle_mrad=1000.*summarize(rms(a)),shaft_Nm=summarize(rms(s)),current_A=summarize(rms(i)),
         shaft_energy_Nm=summarize(energy(raw[...,1],mass,y[...,1])),
         estimate_angle_mrad=1.e3*summarize(abs(v["q"]-table["angle"])))
    lower=.5*abs(external[::2]-external[1::2])
    assert (result["external_mae_Nm"][eq]>=lower[eq]-1.e-8).all()
    result["force_floor_if_same"]=lower
    if "prob"in v:
        classified=np.where(v["prob"]==.5,.5,(v["prob"]>.5)==(np.arange(len(y))%2==0))
        result["type_accuracy"]=summarize(classified)
        result["magnitude_mae_Nm"]=summarize(abs(v["amplitude"]-np.repeat(plant["extra"],2)))
    # The deployment mean cannot read this selector. These arrays are diagnostic comparisons under each law.
    matched=raw[:,:,0].copy()
    if mass.shape[-1]==2:
        matched[1::2]=raw[1::2,:,1]
    for k,term,mult in ((0,"angle_mrad",1.e3),(1,"shaft_Nm",1.)):
        def effects(x):
            return x[:,1:,:,k]-x[:,:1,:,k]
        def interaction(x):
            return x[::2]-x[1::2]
        target=interaction(effects(y))
        error=effects(estimate)-effects(y)
        given=effects(matched)-effects(y)
        result["action_"+term]=mult*summarize(rms(error))
        result["interaction_"+term]=mult*rms(interaction(error))
        result["given_"+term]=mult*rms(interaction(given))
        result["zero_"+term]=mult*rms(target)
        result["known_arm_"+term]=mult*summarize(rms(matched[...,k]-y[...,k]))
        np.testing.assert_allclose(result["interaction_"+term][eq],result["zero_"+term][eq],rtol=0.,atol=1.e-9)
        if mass.shape[-1]==1:
            np.testing.assert_allclose(result["interaction_"+term],result["given_"+term],rtol=0.,atol=1.e-10)
    selected=v["picked"]
    virtual=v["expected"]
    diff=virtual-virtual[:,:1]
    ok=(diff[:,:,1:]<=sim.EPS).all(-1)&(-diff[:,:,0]>.01)
    ok[:,0]=True
    np.testing.assert_array_equal(ok,v["eligible"])
    np.testing.assert_array_equal(np.where(ok,-diff[:,:,0],0.).argmax(1),selected)
    C=table["cost"]
    E=sim.effects(C)
    hit=(E[...,1:]>sim.EPS).any(-1)
    worth=np.where(hit,0.,E[...,0])
    idx=np.arange(len(y)),selected
    gain=E[...,0][idx]
    qualified=summarize(worth[idx])
    highest=summarize(worth.max(1))
    np.testing.assert_allclose(highest,table["upper"],atol=1.e-10,rtol=0.)
    assert (qualified[eq]<=table["shared"][eq]+1.e-9).all()
    bad=hit[idx]
    change=active[idx]
    allowed=summarize(np.where(ok,worth,0.).max(1))
    result.update(qualified_mrad=qualified,gain_mrad=summarize(gain),bad=event(bad),
       harm=event(gain< -sim.EPS),changed=event(change),large=event((E[idx][:,1:]>.01).any(1)),
       bad_changed=event(change&bad),denied_mrad=highest-allowed,regret_mrad=highest-qualified,
       arm_bad=summarize(bad),different_actions=(selected[::2]!=selected[1::2]).astype("d"),
       worse_arm_mrad=np.minimum(gain[::2],gain[1::2]))
    assert all(np.isfinite(x).all()and x.shape==eq.shape for x in result.values())
    return result


def cell(tag,pilot=False):
    a=lab.fetch(tag)
    h=d.get(tag,True)
    ids=np.zeros(len(h["extra"]),dtype=int)if pilot else u.assign(tag)[::2]-6101
    positive=h["extra"]>0.
    assert positive.sum()==len(ids)*7//8
    entries=[]
    cuts=[]
    raw={}
    for method in OPTIONS:
        rows=[]
        for seed in ((6101,)if pilot else SEEDS):
            pack=pred.fetch(tag,method,seed)
            rows.append([judge({k:y[i]for k,y in pack.items()},{k:y[i]for k,y in a.items()},h)for i in range(3)])
        for i,name in enumerate(PHASE):
            values={}
            for k in rows[0][i]:
                all_seeds=np.stack([r[i][k]for r in rows])
                values[k]=all_seeds[ids,np.arange(len(ids))]if k in CONTROL else all_seeds.mean(0)
            sizes=a["equal"][i]
            for subset,mask in (("positive",positive),("null",~positive),("same",positive&sizes),("different",positive&~sizes)):
                if not mask.any():
                    continue
                measures={k:x[mask].mean()for k,x in values.items()}
                if subset=="null"or TIER[tag]=="mixed":
                    measures["type_accuracy"]=""
                if subset!="same":
                    measures["force_floor_if_same"]=""
                w=dict(group=tag,tier=TIER[tag],program=K[tag],model=method,cut=name,subset=subset,
                       parents=int(mask.sum()),identical=int((sizes&mask).sum()),
                       changed_count=int(values["changed"][mask].sum()),events=int(values["bad_changed"][mask].sum()))
                w["conditional_bad"]=w["events"]/w["changed_count"]if w["changed_count"]else ""
                entries.append(dict(**w,**measures))
            for k in (*CORE,*CONDITIONAL):
                raw[method+"."+name+"."+k]=values[k][positive]
            raw["mask."+name]=sizes[positive]
    return entries,raw


def stats(rows,family):
    n=np.array([len(v)for v in rows])
    assert n.min()>1
    mean=np.mean([a.mean()for a in rows])
    se=np.sqrt(sum(a.var(ddof=1)/len(a)for a in rows))/len(rows)
    t=student.isf(.025/family,int(n.min()-1))
    return dict(parents=n.sum(),groups=len(rows),point=mean,lower=mean-t*se,upper=mean+t*se,
       df=int(n.min()-1),family=family,degenerate=int(se==0.),positive=sum(int((a>1.e-12).sum())for a in rows),
       negative=sum(int((a< -1.e-12).sum())for a in rows))


def lines(tag):
    return ROOT/"score"/(tag+".csv"),ROOT/"score"/(tag+".npz"),ROOT/"score"/(tag+".json")


def stage(tag):
    cells,arrays=cell(tag)
    keys=list(dict.fromkeys(k for r in cells for k in r))
    a,f,r=lines(tag)
    export(a,[{k:q.get(k,"")for k in keys}for q in cells])
    save(f,**arrays)
    write(r,dict(shard=sha(f),table=sha(a),source=source(),truth=sha(lab.files(tag)[1]),lock=sha(pred.LOCK)))
    print(tag,len(cells),flush=True)


def summary():
    values={}
    cells=[]
    for tag in TEST:
        a,f,r=lines(tag)
        assert read(r)==dict(shard=sha(f),table=sha(a),source=source(),truth=sha(lab.files(tag)[1]),lock=sha(pred.LOCK))
        values[tag]=load(f)
        cells.extend(table(a))
    means=[]
    tests=[]
    scope=[]
    for tier in ("original","mixed"):
        tags=[k for k in TEST if TIER[k]==tier]
        for name in PHASE:
            for method in OPTIONS:
                for part in ("positive","null","same","different"):
                    rows=[r for r in cells if (r["tier"],r["cut"],r["model"],r["subset"])==(tier,name,method,part)]
                    if not rows:
                        continue
                    included=sum(int(r["parents"])for r in rows)
                    def combine(k):
                        if any(r.get(k,"")==""for r in rows):
                            return ""
                        return sum(float(r[k])*int(r["parents"])for r in rows)/included
                    base=rows[0]
                    metadata=("group","tier","program","model","cut","subset","parents","identical",
                               "changed_count","events","conditional_bad")
                    pool={k:sum(int(x[k])for x in rows)for k in ("identical","changed_count","events")}
                    rate=pool["events"]/pool["changed_count"]if pool["changed_count"]else ""
                    means.append(dict(tier=tier,model=method,cut=name,subset=part,parents=included,
                         **pool,conditional_bad=rate,**{k:combine(k)for k in base if k not in metadata}))
                if method=="inside":
                    continue
                for k in CORE:
                    data=[values[t]["inside."+name+"."+k]-values[t][method+"."+name+"."+k]for t in tags]
                    tests.append(dict(tier=tier,cut=name,metric=k,other=method,**stats(data,378)))
                if tier=="original"and name!="reverse"and method in ALT:
                    for k in CONDITIONAL:
                        dots=[(values[t]["inside."+name+"."+k]-values[t][method+"."+name+"."+k])[values[t]["mask."+name]]for t in tags]
                        scope.append(dict(tier=tier,cut=name,metric=k,other=method,**stats(dots,24)))
    assert len(tests)==756 and len(scope)==24
    keys=list(dict.fromkeys(k for r in means for k in r))
    export(R/"branch_means.csv",[{k:r.get(k,"")for k in keys}for r in means])
    export(R/"branch_tests.csv",tests)
    export(R/"branch_given.csv",scope)
    for tier in ("original","mixed"):
        rows=[r for r in cells if r["tier"]==tier]
        cols=list(dict.fromkeys(k for r in rows for k in r))
        export(R/f"branch_{tier}.csv",[{k:r.get(k,"")for k in cols}for r in rows])
    write(R/"branch_checked.json",dict(source=source(),cells=len(cells),tests=len(tests),conditional=len(scope),
          parents=4096,lock=sha(pred.LOCK),stamps={k:sha(lines(k)[-1])for k in TEST}))
    print("tables",len(means),len(tests),len(scope),len(cells),flush=True)


def pilot():
    records,raw=cell(PILOT,True)
    assert len(raw)==len(OPTIONS)*len(PHASE)*(len(CORE)+len(CONDITIONAL))+3
    x=stats([np.arange(44.)]*4,378)
    np.testing.assert_allclose(x["point"],21.5)
    write(R/"branch_score_pilot.json",dict(source=source(),rows=len(records),fields=len(raw),
        checks=read(lab.files(PILOT)[1])["checks"],options=OPTIONS))
    print("pilot",len(records),len(raw),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="summary":
        summary()
    else:
        stage(sys.argv[1])
