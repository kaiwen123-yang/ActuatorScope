"""Freeze all four readouts, and resolve the same closed-loop demand after the threshold is fixed."""
import sys,time
import numpy as np
import torch as t
from core38 import SRC,SEEDS,read,write,load,save,signed,sha
import shift_gate_select38 as gs
from shift_gate_data38 import EVAL,ROOT,CASES,get,ad
from adapt38 import apply,options,signals
from adapt_score38 import compare,MAIN
from adapt_control38 import rollout,gate
from latent_risk_fit38 import ROOT as PRESSURE
from after38 import wait_stage
from closed38 import export,costs,begin,EPS,COST_NAMES
from control_audit38 import recompute
from score38 import measures
from predict38 import HELD
import laws37
import transfer38 as real

S=ROOT/"stats"
LOCK=S/"forecasts.json"


def version():
    a=read(S/"chosen.json")
    assert a["version"]==gs.model_version() and sha(gs.CUT)==a["threshold"]
    return dict(program=signed(__file__,SRC/"adapt_control38.py",SRC/"adapt_score38.py"),
                threshold=a["threshold"],choice=sha(S/"chosen.json"),filter=sha(PRESSURE/"selected.json"))


def choices(tag,kind,seed):
    key=f"{tag}_{kind}_{seed}"
    path=gs.RECORD/(key+".npz")
    meta=path.with_suffix(".json")
    assert read(S/"chosen.json")["items"][key]==sha(meta) and read(meta)["data"]==sha(path)
    return load(path)


@t.inference_mode()
def forecast(net,v,ids,sel,ak):
    pred=gs.tensor
    x={k:a[ids] for k,a in v.items()if k in ("cmd","packet","ref","open","coast","rx","context","evidence")}
    p,z,_=net.state(signals(x),pred(x["packet"][:,48:]))
    last=pred(x["cmd"][:,-1])
    plans=pred(x["open"])
    out={}
    for mode in gs.MODES:
        knobs=pred(options()[sel[mode][ids]])
        mean=lambda r:(p[:,None,:,None,None]*r).sum(2)
        y=apply(z,last,plans,knobs)
        out[mode+"_open"]=mean(y[...,1:7])
        if not ak:
            ref=pred(x["ref"])
            u=ref.new_zeros(len(p),3,50)
            seq=apply(z,last,u,knobs,pred(x["packet"][:,-1]),ref,laws37.config(HELD,ref.device))
            out[mode+"_sequence"]=mean(seq[...,:7])
            q,s,i=seq[...,4],seq[...,5],seq[...,6]
            rms=lambda a:a.square().mean(-1).sqrt()
            value=t.stack([1000.*rms(q-ref[:,None,None]),i.abs().amax(-1),rms(i),
                     s.abs().amax(-1),rms(s)],-1)
            out[mode+"_expected"]=(value*p[:,None,:,None]).sum(2)
    return {k:a.cpu().numpy()for k,a in out.items()}


def run(nets,ver):
    records={}
    for tag,kind,seed in [*((k,s,0)for k,s in CASES),
                 *(("ak",w,s)for w in real.wave.WAVES for s in SEEDS)]:
        key=f"{tag}_{kind}_{seed}"
        f=ROOT/"forecast"/(key+".npz")
        m=f.with_suffix(".json")
        if not m.exists():
            v=gs.histories(tag,kind,seed)
            choice=choices(tag,kind,seed)
            n=len(v["cmd"])
            who=ad.assign(tag)if tag!="ak"else np.full(n,seed)
            out={}
            for model in SEEDS:
                rows=np.flatnonzero(who==model)
                for start in range(0,len(rows),192):
                    idx=rows[start:start+192]
                    batch=forecast(nets[model],v,idx,choice,tag=="ak")
                    for k,z in batch.items():
                        if k not in out:
                            out[k]=np.full((n,*z.shape[1:]),np.nan,z.dtype)
                        out[k][idx]=z
            for mode in gs.MODES[1:]:
                idem=choice[mode]==0
                for field in (("open",)if tag=="ak"else ("open","sequence","expected")):
                    np.testing.assert_array_equal(out[mode+"_"+field][idem],out["nominal_"+field][idem])
            save(f,**out)
            write(m,dict(version=ver,sha=sha(f)))
        meta=read(m)
        assert meta["version"]==ver and meta["sha"]==sha(f)
        records[key]=meta["sha"]
        print("forecast",key,flush=True)
    assert ver==version() and len(records)==18
    write(LOCK,dict(source=ver,hashes=records))


def readout(tag,kind,seed):
    key=f"{tag}_{kind}_{seed}"
    p=ROOT/"forecast"/(key+".npz")
    assert sha(p)==read(LOCK)["hashes"][key]
    return load(p)


def score():
    assert read(LOCK)["source"]==version()
    records,table,pairs=[],[],[]
    for wave in real.wave.WAVES:
        y=real.targets(wave)
        for seed in SEEDS:
            out=readout("ak",wave,seed)
            for mode in gs.MODES:
                real.measure(records,wave,"belief",seed,mode,out[mode+"_open"][:,0,:,:3],y)
    for tag,kind in CASES:
        v,h=get(tag,kind),get(tag,kind,True)
        y=ad.future(h,v)
        seq=np.stack([ad.advance(v,h,0,np.zeros((len(y),50)),begin(v,h),law)[0]for law in HELD],1)
        truth=dict(sequence=seq[...,:7],grid=seq[...,7:])
        out=readout(tag,kind,0)
        results={}
        for mode in gs.MODES:
            a={k:out[mode+"_"+k] for k in ("open","sequence","expected")}
            estim=measures(a,y,truth,v["ref"].astype("d"),None)
            results[mode]=estim
            table.append(dict(group=tag,profile=kind,method=mode,parents=512,**{k:v0.mean()for k,v0 in estim.items()}))
        for op in gs.MODES[:-1]:
            for k in MAIN:
                row=compare(tag,kind,op,k,results["selective"][k],results[op][k],216)
                row["selective"]=row.pop("guard")
                pairs.append(row)
        print("scored",tag,kind,len(pairs),flush=True)
    assert len(records)==72 and len(table)==48 and len(pairs)==216
    for label,values in [("gate_ak",records),("gate_prediction",table),("gate_pairs",pairs)]:
        export(S/(label+".csv"),values)


def control(nets,ver):
    heads=gate()
    signed_controls={}
    for tag,kind in CASES:
        f=ROOT/"control"/f"{tag}_{kind}.npz"
        meta=f.with_suffix(".json")
        if not meta.exists():
            start=time.monotonic()
            v,h=get(tag,kind),get(tag,kind,True)
            which=ad.assign(tag)
            correction=choices(tag,kind,0)["selective"]
            answers={}
            for seed in SEEDS:
                take=np.flatnonzero(which==seed)
                block=rollout(nets[seed],heads,{k:q[take]for k,q in v.items()},
                              {k:q[take]for k,q in h.items()},correction[take])
                for k,value in block.items():
                    if k not in answers:
                        answers[k]=np.full((2,len(which),*value.shape[2:]),np.nan,value.dtype)
                    answers[k][:,take]=value
            save(f,**answers)
            write(meta,dict(source=ver,data=sha(f),seconds=time.monotonic()-start))
        record=read(meta)
        assert record["source"]==ver and record["data"]==sha(f)
        signed_controls[f.stem]=sha(meta)
        print("locked",tag,kind,record["seconds"],flush=True)
    write(S/"policy.json",dict(source=ver,files=signed_controls))
    rows,pairs=[],[]
    for tag,kind in CASES:
        f=ROOT/"control"/f"{tag}_{kind}.npz"
        assert sha(f)==read(f.with_suffix(".json"))["data"]
        v,h=get(tag,kind),get(tag,kind,True)
        v={k:v[k]for k in ("cmd","packet","ref")}
        ref=v["ref"][:,:20].astype("d")
        x=load(f)
        n=len(ref)
        policies=np.concatenate([np.zeros((1,n,20),"f"),x["plans"].transpose(0,2,1,3).reshape(8,n,20)])
        repeated=np.tile(np.arange(n),9)
        v1={k:q[repeated]for k,q in v.items()}
        h1={k:q[repeated]for k,q in h.items()}
        a=ad.advance(v1,h1,0,policies.reshape(-1,20),begin(v1,h1))[0].reshape(9,n,20,13)
        path=a[1:].reshape(2,4,n,20,13)
        np.testing.assert_array_equal(x["trace"],path[:,-1])
        for j in range(4):
            old=path[:,j-1] if j else np.broadcast_to(a[0],path[:,0].shape)
            np.testing.assert_array_equal(old[:,:,:4*j+1],path[:,j,:,:4*j+1])
        cost=costs(a.transpose(1,0,2,3),ref,h["past"]).transpose(1,0,2)
        base=cost[0]
        series=cost[1:].reshape(2,4,n,13)
        total=series[:,-1]-base
        ledger=np.diff(np.concatenate([np.broadcast_to(base,(2,1,n,13)),series],1),axis=1)
        np.testing.assert_allclose(total,ledger.sum(1),atol=1.e-10,rtol=0.)
        total[...,0]*=-1.
        stats={}
        for i,method in enumerate(("nominal","selective")):
            np.testing.assert_allclose(series[i,-1],recompute(path[i,-1],h["past"],ref),rtol=0.,atol=1.e-10)
            d=total[i]
            event=(d[:,1:]>EPS).any(1)
            trigger=(abs(path[i,-1,:,:,0]-a[0,:,:,0])>EPS).any(1)
            pair=lambda b:b.reshape(-1,2).mean(1)
            any_arm=lambda b:b.reshape(-1,2).any(1).astype("d")
            measures0=dict(gain_mrad=pair(d[:,0]),eligible_mrad=pair(d[:,0]*(~event)),
                violate=any_arm(event),trigger=any_arm(trigger),harm=any_arm(d[:,0]<-EPS))
            stats[method]=measures0
            rows.append(dict(group=tag,profile=kind,method=method,parents=n//2,
                **{k:y.mean()for k,y in measures0.items()},**dict(zip(COST_NAMES[1:],d[:,1:].mean(0))),
                different_arms=int((abs(path[0,-1,:,:,0]-path[1,-1,:,:,0])>EPS).any(1).sum()),
                worst_mrad=measures0["gain_mrad"].min(),
                bad_active=int(any_arm(trigger&event).sum()),changed=int(any_arm(trigger).sum())))
        for k in stats["nominal"]:
            x0=stats["nominal"][k]
            x1=stats["selective"][k]
            sign=1 if k in ("violate","harm")else -1
            row=compare(tag,kind,"nominal",k,sign*x1,sign*x0,60)
            row["selective"]=row.pop("guard")*sign
            row["other"]*=sign
            pairs.append(row)
    assert len(rows)==24 and len(pairs)==60
    export(S/"gate_control.csv",rows)
    export(S/"gate_control_pairs.csv",pairs)
    files={k.name:sha(k)for k in S.glob("*.csv")}
    write(S/"done.json",dict(source=ver,results=files,policy=sha(S/"policy.json"),forecast=sha(LOCK)))
    print("verified",len(rows),len(pairs))


def main():
    if sys.argv[1:]==["after"]:
        wait_stage("gateselect")
    gs.setup()
    nets={s:gs.pred.network("belief",s)for s in SEEDS}
    ver=version()
    run(nets,ver)
    score()
    control(nets,ver)


if __name__=="__main__":
    main()
