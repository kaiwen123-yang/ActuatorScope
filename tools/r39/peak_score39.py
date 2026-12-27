"""Why the 1 ms torque maximum rejects usable feedback plans. Post-hoc diagnostic only."""
from base39 import *
from jobs39 import job,run
import peak_data39 as d
from peak_data39 import TEST,TIER,K,ROOT,LOCK,MODES,sim

R=ROOT/"report"
EPS=sim.EPS
THRESHOLDS=(EPS,1.e-6,1.e-5,1.e-4,.001,.01,.025,.10)
ODDS=(.03,.10,.20,.50)
INPUT=OUT/"state/peakdata.report.json"


def normalized(rows):
    return rows-rows[:,:1]


def physical(r):
    x=normalized(r)
    return -x[:,:,0],(x[:,:,1:]>EPS).any(-1),x[:,:,11]


def study(tag,m,raw,truth):
    use=np.repeat(truth["positive"],2)
    c=raw["price"][use]
    shift=normalized(c)
    expected=-shift[:,:,0]
    a=shift[:,:,7]
    ok=(np.delete(shift[:,:,1:],6,axis=2)<=EPS).all(-1)&(expected>.01)
    ok[:,0]=True
    p=raw["mass"][use]
    paths=raw["links"][use]
    delta=paths[...,2]
    w=p[:,None,:]
    chance=((delta>EPS)*w).sum(-1)
    mode=np.take_along_axis(delta,p.argmax(-1)[:,None,None],axis=2)[...,0]
    assert abs((w*delta).sum(-1)-a).max()<2.e-6
    ref=truth["price"][use]
    dense=truth["fine"][use]
    gain,bad,actual=physical(ref)
    second,bad2,alternate=physical(dense)
    quality=np.where(bad,0.,gain)
    maximum=quality.max(1)
    n=len(gain)
    assert n==896
    keep=ok&(a<=EPS)
    best=np.where(ok,quality,0.).argmax(1)
    rejected=ok&(a>EPS)
    usable=rejected&(~bad)&(gain>0.)
    opt=np.where(keep,quality,0.).max(1)
    expanded=np.where(ok,quality,0.).max(1)
    loss=expanded-opt
    assert loss.min()>=-1.e-11
    ids=np.arange(n)
    winners=loss>1.e-12
    assert usable[ids,best][winners].all()
    block=dict(group=tag,tier=TIER[tag],program=K[tag],model=m,arms=n)
    output=[]
    for name,allow in ([(f"eps_{h:g}",a<=h) for h in THRESHOLDS]+[
              ("drop",np.ones_like(ok)),("true_peak",actual<=EPS),("mode",mode<=EPS)]+
              [(f"prob_{h:g}",chance<=h)for h in ODDS]):
        accepted=ok&allow
        accepted[:,0]=True
        chosen=np.where(accepted,expected,0.).argmax(1)
        idx=ids,chosen
        y=quality[idx]
        b=bad[idx]
        fine=np.where(bad2[idx],0.,second[idx])
        base=maximum-np.where(accepted,quality,0.).max(1)
        event=lambda x:x.reshape(-1,2).any(-1)
        output.append(dict(**block,rule=name,raw_mrad=gain[idx].mean(),qualified_mrad=y.mean(),
             burden=event(b).mean(),harm=event(gain[idx]<-EPS).mean(),arm_bad=b.mean(),denied=base.mean(),
             altered=event(chosen!=0).mean(),tail_mrad=gain[idx].min(),increase=actual[idx].max(),
             fine_mrad=fine.mean(),fine_burden=event(bad2[idx]).mean(),changed_by_mesh=int((bad2[idx]!=b).sum())))
    peaks=truth["links"][use]
    # Compare the best actually safe candidate blocked solely by the forecast peak
    # with the best item still available. An arm contributes once.
    cond=np.take_along_axis(paths,p.argmax(-1)[:,None,None,None],axis=2)[:,:,0]
    idx=ids,best
    raise_by=a[idx]
    eligible_gain=loss.sum()
    fraction=lambda yes:float(loss[yes].sum())
    cell=dict(**block,viable_candidates=int(ok[:,1:].sum()),denied_peak=int(rejected.sum()),
      safe_and_positive=int(usable.sum()),loss_arms=int(winners.sum()),total_mrad=eligible_gain,
      average_mrad=loss.mean(),mesh_changed=int(((actual>EPS)!=(alternate>EPS))[idx][winners].sum()),
      reversal=int((bad2[idx]&winners).sum()),real_peak_tied=fraction(abs(actual[idx])<=EPS),
      first_peak=fraction(peaks[:,0,7]==0),real_prefix=fraction(peaks[idx][:,8]>0),
      dominant_tied=fraction(abs(mode[idx])<=EPS),prob_le_03=fraction(chance[idx]<=.03),
      prob_le_20=fraction(chance[idx]<=.20),dominant_error=fraction(mode[idx]>EPS),
      peak_after_change=fraction(cond[idx][:,7]>=cond[idx][:,11]),
      prime_before=fraction(cond[:,0,7]<cond[idx][:,11]),
      dominant_base_earlier=fraction(cond[:,0,7]<peaks[:,0,7]),
      estimated_later=fraction(cond[:,0,7]>peaks[:,0,7]),
      trigger_erased=fraction(raise_by<=1.e-5),max_prefix=float(paths[...,9].max()))
    spans=[]
    left=EPS
    for stop in (*THRESHOLDS[1:],np.inf):
        b=(a>left)&(a<=stop)
        owned=b[idx]&winners
        spans.append(dict(**block,low=left,high=stop if np.isfinite(stop)else "above",
           population=int((b&rejected).sum()),feasible=int((b&usable).sum()),wins=int(owned.sum()),
           loss_mrad=fraction(owned),correct=int((owned&(actual[idx]>EPS)).sum())))
        left=stop
    assert abs(sum(k["loss_mrad"]for k in spans)-eligible_gain)<1.e-8
    return cell,output,spans


def report():
    frames=[]
    snippets=[]
    bands=[]
    for tag in TEST:
        v=d.get(tag,None)
        for m in MODES:
            x,y,z=study(tag,m,d.get(tag,m),v)
            frames.append(x)
            snippets.extend(y)
            bands.extend(z)
    old=table(OUT/"branch/report/branch_means.csv")
    verify=[]
    summary=[]
    details=[]
    sizes=[]
    for tier in ("original","mixed"):
        for m in MODES:
            use=lambda rows:[q for q in rows if q["tier"]==tier and q["model"]==m]
            keep=dict(tier=tier,model=m,parents=1792)
            group=use(frames)
            assert len(group)==4
            add=lambda key:sum(v[key]for v in group)
            keys=list(group[0])
            part={k:add(k)for k in keys[keys.index("viable_candidates"):keys.index("average_mrad")]}
            stats={k:add(k)for k in ["mesh_changed","reversal"]}
            for k in keys[keys.index("real_peak_tied"):keys.index("max_prefix")]:
                stats[k]=add(k)/part["total_mrad"]
            stats["max_prefix"]=max(q["max_prefix"]for q in group)
            details.append({**keep,**part,"per_arm_mrad":part["total_mrad"]/3584,**stats})
            for band in THRESHOLDS:
                r=[v for v in use(bands)if v["low"]==band]
                assert len(r)==4
                totals={k:sum(x[k]for x in r)for k in ("population","feasible","wins","loss_mrad","correct")}
                sizes.append(dict(**keep,low=band,high=r[0]["high"],**totals,fraction=totals["loss_mrad"]/part["total_mrad"]))
            for rule in dict.fromkeys(x["rule"]for x in snippets):
                r=[v for v in use(snippets)if v["rule"]==rule]
                assert len(r)==4
                q={k:np.mean([v[k]for v in r]) for k in list(r[0])[6:]}
                q["tail_mrad"]=min(a["tail_mrad"]for a in r)
                q["increase"]=max(a["increase"]for a in r)
                q["changed_by_mesh"]=sum(v["changed_by_mesh"]for v in r)
                summary.append(dict(**keep,rule=rule,**q))
                if rule==f"eps_{EPS:g}":
                    ref=next(o for o in old if (o["model"],o["cut"],o["tier"],o["subset"])==(m,"reverse",tier,"positive"))
                    verify.extend([abs(q["qualified_mrad"]-float(ref["qualified_mrad"])),
                       abs(q["denied"]-float(ref["denied_mrad"])),abs(q["burden"]-float(ref["bad"]))])
    assert max(verify)<2.e-10
    for k,rows in (("detail",details),("sensitivity",summary),("origins",frames),("bands",sizes),("programs",snippets)):
        export(R/("peak_"+k+".csv"),rows)
    write(R/"peak_check.json",dict(regression=max(verify),parents=3584,models=MODES,
          source={**d.source(),**signed(__file__)},lock=sha(LOCK),programs=len(snippets)))
    print("exact original regression",max(verify),len(snippets),flush=True)


def graph():
    outputs=[R/("peak_"+k+".csv")for k in ("detail","sensitivity","origins","bands","programs")]
    yield job("score",["peak_score39.py","report"],[*outputs,R/"peak_check.json"],
          sources=[Path(d.__file__),*d.FIXED],inputs=[LOCK,INPUT,OUT/"branch/report/branch_means.csv"])


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        run("peakscore",graph(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
