"""Freeze both previously selected strategies. Re-run their feedback on four hidden firmwares."""
import sys,time
import fcntl
import numpy as np
import torch as t
from core38 import D,SEEDS,read,write,sha,save,load,signed
from after38 import wait_stage
from closed38 import costs,COST_NAMES,export,EPS,T
from firmware38 import X,ALL,TAGS,advance,begin,assignment,read_case
from firmware_predict38 import SIG
from latent_risk_run38 import ROOT,OPTIONS,ranks,code,planner,fit,cert
from control_audit38 import recompute

REQUEST=(0,4,8,12)
STORE=X/"control"


def stamp():
    return dict(source=sha(__file__),model=code(),selection=sha(ROOT/"selected.json"),
        forecasts=sha(SIG),selected=read(ROOT/"selected.json")["picked"])


def rows(tag,kind):
    full=read_case(tag,kind)
    visible={k:v for k,v in full.items() if k in ("cmd","packet","ref") or k.startswith("fit_")}
    return visible,read_case(tag,kind,True)


def restrict(v,idx):
    return {k:x[idx]for k,x in v.items()}


@t.inference_mode()
def query(net,models,cmd,rx,cal,target,incumbent,lag,choices):
    n=len(cmd)
    plans=np.empty_like(incumbent)
    scores=np.empty((n,13),"f")
    for i in range(0,n,384):
        indices=np.arange(i,min(i+384,n))
        idx=np.pad(indices,(0,384-len(indices)),mode="edge")
        snap=planner.Snapshot("belief",net,cmd[idx],rx[idx],restrict(cal,idx))
        panel=planner.features(snap,target[idx],incumbent[idx],lag,"mean_dir","native")
        a,b=ranks(models,snap,panel,incumbent[idx],target[idx],lag)
        hit=(np.arange(len(indices)),choices[indices])
        plans[indices],scores[indices]=a[hit],b[hit]
    np.testing.assert_array_equal(plans[:,:lag],incumbent[:,:lag])
    return plans,scores


def trial(tag,profile,lag,net,models,visible,hidden,selected):
    n=len(visible["cmd"])
    ids=np.array([OPTIONS.index(k) for k in (selected,"mean","strict")])
    copies=np.tile(np.arange(n),3)
    roles=np.repeat(ids,n)
    v,h=restrict(visible,copies),restrict(hidden,copies)
    cal={k:b for k,b in v.items() if k.startswith("fit_")}
    cmd,sense=v["cmd"].copy(),v["packet"].copy()
    current=begin(v,h)
    offsets=np.zeros((len(cmd),T),"f")
    seq,acts,cuts,elapsed=[],[],[],[]
    for start,end in zip(REQUEST,(*REQUEST[1:],T)):
        stamp_time=time.monotonic()
        plan,scores=query(net,models,cmd,sense,cal,v["ref"][:,start:T],offsets[:,start:],lag,roles)
        elapsed.append(time.monotonic()-stamp_time)
        offsets[:,start:]=plan
        acts.append(scores)
        cuts.append(offsets.copy())
        y,rx,current=advance(profile,v,h,start,offsets[:,start:end],current)
        cmd=np.column_stack([cmd,y[:,:,0]])
        sense=np.concatenate((sense,rx),axis=1)
        seq.append(y)
    data=dict(trace=np.concatenate(seq,1),plans=np.stack(cuts,1),decision=np.stack(acts,1))
    data={k:b.reshape(3,n,*b.shape[1:]) for k,b in data.items()}
    if tag=="xf_future":
        at=hidden["z"][1::2,16]-160
        mask=np.arange(T)[None]<=at[:,None]
        assert np.all(abs(data["trace"][:,::2,:,0]-data["trace"][:,1::2,:,0])[:,mask]<=1.e-6)
        for j,r in enumerate(REQUEST):
            np.testing.assert_allclose(data["plans"][:,::2,j][:,at>=r],data["plans"][:,1::2,j][:,at>=r],
                rtol=0.,atol=1.e-6)
    return data,elapsed


def token(tag,profile,lag):
    return STORE/f"{tag}_{profile}_{lag}.npz"


def lock(tag,profile,lag,observers,models,source):
    out=token(tag,profile,lag)
    meta=out.with_suffix(".json")
    if meta.exists():
        r=read(meta)
        assert r["sha"]==sha(out) and r["version"]==source
        return
    v,h=rows(tag,profile)
    choice=np.repeat(assignment(tag),2)
    result={}
    elapsed=[]
    for seed in SEEDS:
        idx=np.flatnonzero(choice==seed)
        block,times=trial(tag,profile,lag,observers[seed],models,restrict(v,idx),restrict(h,idx),
                          source["selected"][str(lag)])
        for k,a in block.items():
            if k not in result:
                result[k]=np.full((3,len(choice),*a.shape[2:]),np.nan,a.dtype)
            result[k][:,idx]=a
        elapsed+=times
    save(out,**result)
    write(meta,dict(version=source,sha=sha(out),seconds=elapsed))
    print("locked",tag,profile,lag,round(sum(elapsed),1),flush=True)


def evaluate(tag,profile,lag,source):
    file=token(tag,profile,lag)
    meta=read(file.with_suffix(".json"))
    assert meta["sha"]==sha(file) and meta["version"]==source
    v,h=rows(tag,profile)
    ref=v["ref"][:,:T].astype("d")
    trial=load(file)
    if profile=="release":
        other=load(token(tag,"base",lag))
        np.testing.assert_array_equal(trial["trace"][:,:,:4],other["trace"][:,:,:4])
        np.testing.assert_array_equal(trial["plans"][:,:,:2],other["plans"][:,:,:2])
    # Replay the policy after each proposed edit from the identical initial world.
    n=len(ref)
    zero=np.zeros((1,n,T),"f")
    plans=np.concatenate([zero,trial["plans"].transpose(0,2,1,3).reshape(12,n,T)],axis=0)
    idx=np.tile(np.arange(n),len(plans))
    a,b=restrict(v,idx),restrict(h,idx)
    tr=advance(profile,a,b,0,plans.reshape(-1,T),begin(a,b))[0].reshape(13,n,T,13)
    path=tr[1:].reshape(3,4,n,T,13)
    np.testing.assert_array_equal(path[:,-1],trial["trace"])
    for j,at in enumerate(REQUEST):
        prior=path[:,j-1] if j else np.broadcast_to(tr[0],path[:,j].shape)
        np.testing.assert_array_equal(prior[:,:,:at+lag],path[:,j,:,:at+lag])
    prices=costs(tr.transpose(1,0,2,3),ref,h["past"]).transpose(1,0,2)
    base=prices[0]
    series=prices[1:].reshape(3,4,n,13)
    total=series[:,-1]-base
    total[...,0]*=-1.
    start=np.broadcast_to(base,(3,1,n,13))
    delta=np.diff(np.concatenate((start,series),1),axis=1)
    delta[...,0]*=-1.
    np.testing.assert_allclose(total,delta.sum(1),rtol=0.,atol=1.e-10)
    fork=abs(trial["trace"][...,0]-tr[:1,:,:,0])>EPS
    for j in range(3):
        second=recompute(trial["trace"][j],h["past"],ref)
        np.testing.assert_allclose(second,series[j,-1],atol=1.e-10,rtol=0.)
    return base,total,fork.any(-1)


def report(source):
    summary,tests=[],[]
    for tag,profile in ALL:
        for lag in (4,1):
            base,total,active=evaluate(tag,profile,lag,source)
            for j,name in enumerate([source["selected"][str(lag)],"mean","strict"]):
                d=total[j]
                n=len(d)//2
                y=d.reshape(n,2,13).mean(1)
                gain=y[:,0]
                bad=(d[:,1:]>EPS).any(1)
                touch=active[j].reshape(n,2).any(1)
                b=(bad&active[j]).reshape(n,2).any(1)
                c=cert.certificate(n,int(touch.sum()),int(b.sum()),.05/72.)
                if j:
                    c["accepted"]=""
                summary.append(dict(group=tag,profile=profile,lag=lag,rule=name,primary=int(j==0),**c,
                    base_track_mrad=base[:,0].mean(),gain_mrad=gain.mean(),
                    eligible_mrad=np.where(bad,0.,d[:,0]).mean(),violate=bad.reshape(n,2).any(1).mean(),
                    harm=(d[:,0]<-EPS).reshape(n,2).any(1).mean(),
                    over01=(d[:,1:]>.01).any(1).reshape(n,2).any(1).mean(),
                    untriggered_bad=int((bad&~active[j]).sum()),worst_mrad=gain.min(),
                    tail_mrad=np.sort(gain)[:int(np.ceil(n*.05))].mean(),
                    **dict(zip(COST_NAMES[1:],y[:,1:].mean(0)))))
                if j==0:
                    from scipy.stats import t as student
                    for z,k in enumerate(COST_NAMES):
                        a=y[:,z]*(1. if z==0 else -1.)
                        half=-student.ppf(.025/468,n-1)*a.std(ddof=1)/np.sqrt(n)
                        tests.append(dict(group=tag,profile=profile,lag=lag,rule=name,metric=k,
                              n=n,family=468,benefit=a.mean(),low=a.mean()-half,high=a.mean()+half,
                              positive=int(a.mean()>half),negative=int(a.mean() < -half)))
            print("checked",tag,profile,lag,flush=True)
    assert len(tests)==468 and len(summary)==108
    for name,records in (("firmware_policy",summary),("firmware_policy_tests",tests)):
        export(X/"tables"/(name+".csv"),records)
    write(X/"tables/firmware_policy.json",dict(version=source,records=len(summary),tests=len(tests),
         primary=sum(x["primary"] for x in summary),executions=108*1024,parents=2048,
         output={k:sha(X/"tables"/(k+".csv"))for k in ("firmware_policy","firmware_policy_tests")}))


def run():
    guard=(STORE/"lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    planner.npred.setup()
    assert read(SIG)["files"]==528
    source=stamp()
    assert source["selected"]=={"1":"mean_features_15","4":"reconsider_08"}
    models=fit.fetch()
    observers={seed:planner.make("belief",seed)for seed in SEEDS}
    for tag,profile in ALL:
        for lag in (4,1):
            lock(tag,profile,lag,observers,models,source)
    assert source==stamp()
    report(source)


def pilot():
    from core38 import checked
    import closed38 as original
    planner.npred.setup()
    v=planner.old.visible("pilot_shift",8)
    h={k:a[:8]for k,a in checked("pilot_shift","teacher",("x","z","noise","past")).items()}
    model=planner.make("belief",6101)
    models=fit.fetch()
    selected=read(ROOT/"selected.json")["picked"]
    report=[]
    for lag in (4,1):
        data,_=trial("xf_future","base",lag,model,models,v,h,selected[str(lag)])
        zero=np.zeros((8,1,T),"f")
        candidate=np.concatenate([zero,data["plans"].transpose(1,0,2,3).reshape(8,12,T)],axis=1)
        repeated=original.advance("pilot_shift",original.begin(v,h),v["ref"][:,:20],h["z"],
                 h["noise"][:,:20],candidate)[0]
        path=repeated[:,1:].reshape(8,3,4,T,13).transpose(1,2,0,3,4)
        np.testing.assert_array_equal(path[:,-1],data["trace"])
        for j,tick in enumerate(REQUEST):
            prior=path[:,j-1] if j else np.broadcast_to(repeated[:,0],path[:,0].shape)
            np.testing.assert_array_equal(path[:,j,:,:tick+lag],prior[:,:,:tick+lag])
        report.append(dict(lag=lag,arms=8,policies=3,decisions=4,matching=True))
    write(X/"tables/firmware_control_pilot.json",dict(probes=report,source=sha(__file__)))
    print(report)


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:
        pilot()
        raise SystemExit
    if sys.argv[1:]==["after"]:
        wait_stage("xfforecast")
    run()
