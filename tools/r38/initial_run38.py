"""A pre-intervention detector. Reuse the frozen observer, historical proposals and policy."""
from pathlib import Path
import sys,time
import numpy as np
import torch as t
from core38 import D,SRC,SEEDS,read,write,load,save,sha,signed
from initial_data38 import Q,MAIN,CASES,MARK,CAL,MODES,get,ad
import adapt_forecast38 as estimation
import adapt_control38 as control
from adapt_score38 import compare,MAIN as METRICS
from closed38 import export,begin,EPS,COST_NAMES,costs
from control_audit38 import recompute
from score38 import measures
from after38 import wait_stage

ACTIONS=("nominal","initial")


def source():
    marker=read(MARK)
    assert sha(MAIN/"init_cal.csv")==marker["table"]
    for name,sig in marker["reference"].items():
        assert sha(CAL/(name+".npz"))==sig
    return dict(inputs=sha(MAIN/"sources.json"),threshold=sha(MARK),
          code=signed(__file__,SRC/"initial_data38.py",estimation.__file__,control.__file__),
          observer=estimation.signatures(),choice=control.version())


def method(x,name,mode):
    default=x["nominal_"+name]
    fit=x["guard_"+name]
    if mode=="nominal":
        return default
    if mode=="previous":
        return fit
    assert mode=="initial"
    rank=x["alarm"].reshape((len(fit),)+(1,)*(fit.ndim-1))
    return np.where(rank,fit,default)


def make(tag,kind,seed,nets,ver):
    key=f"{tag}_{kind}_{seed}"
    p=Q/"forecast"/(key+".npz")
    m=p.with_suffix(".json")
    if m.exists():
        assert read(m)["ver"]==ver and sha(p)==read(m)["data"]
        return sha(m)
    v=estimation.real.inputs(kind) if tag=="ak" else get(tag,kind)
    score=v["fit_score"].reshape(-1)
    alert=score>read(MARK)["threshold"]
    n=len(score)
    predictions=dict(alarm=alert,fit_score=score)
    ids=ad.assign(tag) if tag!="ak" else np.full(n,seed)
    if tag!="ak":
        np.testing.assert_array_equal(alert[::2],alert[1::2])
        if kind=="late":
            before=load(Q/"forecast"/(tag+"_standard_0.npz"),"alarm","fit_score")
            np.testing.assert_array_equal(before["fit_score"],score)
            np.testing.assert_array_equal(before["alarm"],alert)
    for s in SEEDS:
        idx=np.flatnonzero(ids==s)
        if len(idx):
            values,_=estimation.batch(nets[s],v,idx,tag=="ak")
            for k,a in values.items():
                if k=="guard" or k.startswith(("guard_open","guard_sequence","guard_expected","nominal_")):
                    if k not in predictions:
                        predictions[k]=np.empty((n,*a.shape[1:]),dtype=a.dtype)
                    predictions[k][idx]=a
    predictions["initial"]=np.where(alert,predictions["guard"],0)
    save(p,**predictions)
    write(m,dict(ver=ver,data=sha(p)))
    print("locked",key,int(alert.sum()),int((predictions["initial"]>0).sum()),flush=True)
    return sha(m)


def load_predictions(tag,kind,s=0):
    key=f"{tag}_{kind}_{s}"
    p=Q/"forecast"/(key+".npz")
    m=p.with_suffix(".json")
    a=read(MAIN/"forecasts.json")["files"]
    assert a[key]==sha(m) and read(m)["data"]==sha(p)
    return load(p)


def report():
    rows,arm,paired,selection=[],[],[],[]
    real=estimation.real
    for wave in real.wave.WAVES:
        y=real.targets(wave)
        for s in SEEDS:
            x=load_predictions("ak",wave,s)
            selection.append(dict(group="ak",profile=wave,seed=s,arms=len(y),parents="",
               alarm_arms=int(x["alarm"].sum()),alarm_parents="",accepted_arms=int((x["initial"]>0).sum()),
               accepted_parents="",previous_arms=int((x["guard"]>0).sum()),median_score=np.median(x["fit_score"])))
            for mode in MODES:
                real.measure(arm,wave,"belief",s,mode,method(x,"open",mode)[:,0,:,:3],y)
    for tag,kind in CASES:
        x=load_predictions(tag,kind)
        v,h=get(tag,kind),get(tag,kind,True)
        y=ad.future(h,v)
        a=np.stack([ad.advance(v,h,0,np.zeros((len(y),50)),begin(v,h),law)[0]for law in estimation.HELD],1)
        outcome=dict(sequence=a[...,:7],grid=a[...,7:])
        stats={}
        for mode in MODES:
            sel={k:method(x,k,mode) for k in ("open","sequence","expected")}
            stats[mode]=measures(sel,y,outcome,v["ref"].astype("d"),None)
            rows.append(dict(group=tag,profile=kind,mode=mode,parents=len(y)//2,
                **{k:a0.mean()for k,a0 in stats[mode].items()}))
        for key in METRICS:
            for m in ("nominal","previous"):
                b=compare(tag,kind,m,key,stats["initial"][key],stats[m][key],144)
                b["initial"]=b.pop("guard")
                paired.append(b)
        anyarm=lambda u:int(u.reshape(-1,2).any(1).sum())
        selection.append(dict(group=tag,profile=kind,seed=0,arms=len(y),parents=len(y)//2,
            alarm_arms=int(x["alarm"].sum()),alarm_parents=anyarm(x["alarm"]),
            accepted_arms=int((x["initial"]>0).sum()),accepted_parents=anyarm(x["initial"]>0),
            previous_arms=int((x["guard"]>0).sum()),median_score=np.median(x["fit_score"])))
        print("assessed",tag,kind,len(paired),flush=True)
    assert (len(rows),len(arm),len(paired),len(selection))==(36,54,144,18)
    for stem,values in (("init_prediction",rows),("init_ak",arm),("init_paired",paired),("init_activation",selection)):
        export(MAIN/(stem+".csv"),values)


def run_controls(nets,heads,ver):
    controls={}
    for tag,kind in CASES:
        file=Q/"control"/(tag+"_"+kind+".npz")
        meta=file.with_suffix(".json")
        if not meta.is_file():
            start=time.monotonic()
            v,h=get(tag,kind),get(tag,kind,True)
            chosen=load_predictions(tag,kind)["initial"]
            group=ad.assign(tag)
            outputs={}
            for s in SEEDS:
                idx=np.flatnonzero(group==s)
                run=control.rollout(nets[s],heads,{k:x[idx]for k,x in v.items()},
                        {k:x[idx]for k,x in h.items()},chosen[idx])
                for k,x in run.items():
                    if k not in outputs:
                        outputs[k]=np.full((2,len(group),*x.shape[2:]),np.nan,x.dtype)
                    outputs[k][:,idx]=x
            save(file,**outputs)
            write(meta,dict(data=sha(file),source=ver,seconds=time.monotonic()-start))
        info=read(meta)
        assert info["source"]==ver and info["data"]==sha(file)
        controls[meta.name]=sha(meta)
        print("policy",tag,kind,round(info["seconds"],1),flush=True)
    write(MAIN/"decisions.json",dict(entries=controls,ver=ver))
    records,tests=[],[]
    for tag,kind in CASES:
        v,h=get(tag,kind),get(tag,kind,True)
        file=Q/"control"/(tag+"_"+kind+".npz")
        assert read(file.with_suffix(".json"))["data"]==sha(file)
        plan=load(file)
        ref=v["ref"][:,:20].astype("d")
        n=len(ref)
        seq=np.concatenate([np.zeros((1,n,20),"f"),plan["plans"].transpose(0,2,1,3).reshape(8,n,20)])
        ids=np.tile(np.arange(n),9)
        a,b={k:v[k][ids]for k in ("cmd","packet","ref")},{k:q[ids] for k,q in h.items()}
        rerun=ad.advance(a,b,0,seq.reshape(-1,20),begin(a,b))[0].reshape(9,n,20,13)
        trace=rerun[1:].reshape(2,4,n,20,13)
        np.testing.assert_array_equal(trace[:,-1],plan["trace"])
        for j in range(4):
            prev=trace[:,j-1] if j else np.broadcast_to(rerun[0],trace[:,0].shape)
            np.testing.assert_array_equal(prev[:,:,:j*4+1],trace[:,j,:,:j*4+1])
        old=costs(rerun.transpose(1,0,2,3),ref,h["past"]).transpose(1,0,2)
        moments=old[1:].reshape(2,4,n,13)
        total=moments[:,-1]-old[0]
        edges=np.diff(np.concatenate([np.broadcast_to(old[0],(2,1,n,13)),moments],1),axis=1)
        np.testing.assert_allclose(edges.sum(1),total,atol=1.e-10,rtol=0.)
        total[...,0]*=-1.
        result={}
        for j,m in enumerate(ACTIONS):
            np.testing.assert_allclose(recompute(trace[j,-1],h["past"],ref),moments[j,-1],atol=1.e-9,rtol=0.)
            d=total[j]
            problem=(d[:,1:]>EPS).any(1)
            act=(abs(trace[j,-1,:,:,0]-rerun[0,:,:,0])>EPS).any(1)
            pair=lambda x:x.reshape(-1,2).mean(1)
            hit=lambda x:x.reshape(-1,2).any(1).astype("d")
            g=dict(gain_mrad=pair(d[:,0]),eligible_mrad=pair(d[:,0]*(~problem)),
                violate=hit(problem),harm=hit(d[:,0]<-EPS),trigger=hit(act))
            result[m]=g
            records.append(dict(group=tag,profile=kind,mode=m,parents=n//2,
                   **{k:y.mean() for k,y in g.items()},**dict(zip(COST_NAMES[1:],d[:,1:].mean(0))),
                   changed=int(hit(act).sum()),bad=int(hit(act&problem).sum()),worst_mrad=g["gain_mrad"].min(),
                   differing=int((abs(trace[1,-1,:,:,0]-trace[0,-1,:,:,0])>EPS).any(1).sum())))
        for k in result["initial"]:
            sign=1 if k in ("violate","harm")else -1
            r=compare(tag,kind,"nominal",k,sign*result["initial"][k],sign*result["nominal"][k],60)
            r["initial"]=r.pop("guard")*sign
            r["other"]*=sign
            tests.append(r)
    assert len(records)==24 and len(tests)==60
    export(MAIN/"init_control.csv",records)
    export(MAIN/"init_control_pairs.csv",tests)
    write(MAIN/"verified.json",dict(source=ver,tables={p.name:sha(p)for p in sorted(MAIN.glob("*.csv"))},
               forecasts=sha(MAIN/"forecasts.json"),actions=sha(MAIN/"decisions.json"),parents=2048))
    print("verified",len(tests),flush=True)


def run():
    estimation.frozen.setup()
    nets={s:estimation.frozen.network("belief",s)for s in SEEDS}
    ver=source()
    entries={}
    for tag,kind,s in [*(("ak",w,s)for w in estimation.real.wave.WAVES for s in SEEDS),*((k,p,0)for k,p in CASES)]:
        entries[f"{tag}_{kind}_{s}"]=make(tag,kind,s,nets,ver)
    assert len(entries)==18 and ver==source()
    write(MAIN/"forecasts.json",dict(files=entries,version=ver))
    report()
    run_controls(nets,control.gate(),ver)


if __name__=="__main__":
    if sys.argv[1:]==["after"]:
        wait_stage("initialdata")
    run()
