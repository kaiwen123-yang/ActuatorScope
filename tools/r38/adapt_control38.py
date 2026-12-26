"""Closed-loop effect of a drive correction selected strictly before the first new command."""
import sys,time
import numpy as np
import torch as t
from core38 import SEEDS,sha,read,write,save,load,signed
from adapt_data38 import B,CASES,get,assign,advance
from adapt38 import options,apply
from adapt_forecast38 import LOCK,signatures
from adapt_score38 import compare,output
from latent_swap38 import filter_mean,gate
from firmware_control38 import restrict
from after38 import wait_stage
from closed38 import begin,costs,export,EPS,COST_NAMES
from control_audit38 import recompute
import latent_planner38 as p
from latent_risk_fit38 import ROOT as R
import laws37
import latent_swap38

DIR=B/"loop"
TICKS=(0,4,8,12)


def version():
    return dict(program=signed(__file__,latent_swap38.__file__),definition=p.code(),
          forecasts=sha(LOCK),selected=sha(R/"selected.json"),heads=sha(R/"fitted.json"))


class Adapted(p.Snapshot):
    def __init__(self,net,command,packet,context,theta):
        self.name="belief"
        self.net=net
        self.state=p.npred.snapshot("belief",net,command,packet,context)
        self.previous=p.tensor(command[:,-1])
        self.measured=p.tensor(packet[:,-1])
        self.theta=p.tensor(theta)

    def query(self,goal,proposals):
        mass,z,_=self.state
        law=laws37.config((laws37.CONTINUE,)*proposals.size(1),goal.device)
        y=apply(z,self.previous,proposals,self.theta,self.measured,goal,law)
        return y,mass


@t.inference_mode()
def solve(net,heads,u,rx,proposal,ref,theta,start,initial):
    if start:
        cal={k[4:]:v for k,v in initial.items()if k.startswith("fit_")}
        features=p.old.bank.observe(cal,u,rx)
    else:
        features=initial
    snap=Adapted(net,u,rx,features,theta)
    data=p.features(snap,ref,proposal,1,"mean_dir","native")
    a,choice,_=filter_mean(data,ref.shape[1],heads)
    np.testing.assert_array_equal(a[:,:1],proposal[:,:1])
    return a,choice


def build_visible(tag,kind):
    # Recreate the same causal start, with a reusable physical fit for later messages.
    import fit37
    v=get(tag,kind)
    cal=fit37.calibration(v["cmd"],v["packet"])
    v.update({"fit_"+k:b for k,b in cal.items()})
    b=p.old.bank.observe(cal,v["cmd"],v["packet"])
    for k in ("rx","context","coast","evidence"):
        np.testing.assert_array_equal(b[k],v[k])
    return v


def rollout(net,heads,v,h,choice):
    n=len(choice)
    use=np.tile(np.arange(n),2)
    start=restrict(v,use)
    hidden=restrict(h,use)
    cmd,packet=start["cmd"],start["packet"]
    pos=begin(start,hidden)
    before=np.zeros((len(use),20),"f")
    params=options()[np.concatenate([np.zeros_like(choice),choice])]
    observations,plans,actions=[],[],[]
    for t0,t1 in zip(TICKS,(4,8,12,20)):
        outputs,selected=[],[]
        for j in range(0,2*n,384):
            take=np.arange(j,min(j+384,2*n))
            ix=np.pad(take,(0,384-len(take)),mode="edge")
            view={k:q[ix]for k,q in start.items() if k in ("context","coast","rx","evidence") or k.startswith("fit_")}
            a,b=solve(net,heads,cmd[ix],packet[ix],before[ix,t0:],start["ref"][ix,t0:20],params[ix],t0,view)
            outputs.append(a[:len(take)])
            selected.append(b[:len(take)])
        before[:,t0:]=np.concatenate(outputs)
        plans.append(before.copy())
        actions.append(np.concatenate(selected))
        y,r,pos=advance(start,hidden,t0,before[:,t0:t1],pos)
        observations.append(y)
        cmd=np.concatenate([cmd,y[:,:,0]],1)
        packet=np.concatenate([packet,r],1)
    result=dict(trace=np.concatenate(observations,1),plans=np.stack(plans,1),decision=np.stack(actions,1))
    for name,value in result.items():
        z=value.reshape(2,n,*value.shape[1:])
        np.testing.assert_array_equal(z[0,choice==0],z[1,choice==0])
        result[name]=z
    return result


def evaluate(tag,kind,source):
    f=DIR/f"{tag}_{kind}.npz"
    info=read(f.with_suffix(".json"))
    assert sha(f)==info["data"] and info["source"]==source
    v,h=get(tag,kind),get(tag,kind,True)
    ref=v["ref"][:,:20].astype("d")
    n=len(ref)
    a=load(f)
    repeats=np.tile(np.arange(n),9)
    plans=np.concatenate([np.zeros((1,n,20),"f"),a["plans"].transpose(0,2,1,3).reshape(8,n,20)],0)
    w=restrict({k:v[k]for k in ("cmd","packet","ref")},repeats)
    b=restrict(h,repeats)
    y=advance(w,b,0,plans.reshape(-1,20),begin(w,b))[0].reshape(9,n,20,13)
    seq=y[1:].reshape(2,4,n,20,13)
    np.testing.assert_array_equal(seq[:,-1],a["trace"])
    for j,tick in enumerate(TICKS):
        prev=seq[:,j-1] if j else np.broadcast_to(y[0],seq[:,0].shape)
        np.testing.assert_array_equal(prev[:,:,:tick+1],seq[:,j,:,:tick+1])
    c=costs(y.transpose(1,0,2,3),ref,h["past"]).transpose(1,0,2)
    before=c[0]
    after=c[1:].reshape(2,4,n,13)
    delta=after[:,-1]-before
    edges=np.diff(np.concatenate([np.broadcast_to(before,(2,1,n,13)),after],1),axis=1)
    np.testing.assert_allclose(delta,edges.sum(1),atol=1.e-10,rtol=0.)
    delta[:,:,0]*=-1.
    summary=[]
    comparisons=[]
    values=[]
    for j,method in enumerate(("nominal","guard")):
        d=delta[j]
        np.testing.assert_allclose(after[j,-1],recompute(seq[j,-1],h["past"],ref),rtol=0.,atol=1.e-9)
        pair=lambda a:a.reshape(-1,2).mean(1)
        hit=lambda a:a.reshape(-1,2).any(1).astype(float)
        event=(d[:,1:]>EPS).any(1)
        active=(abs(seq[j,-1,:,:,0]-y[0,:,:,0])>EPS).any(1)
        row=dict(gain_mrad=pair(d[:,0]),eligible_mrad=pair(np.where(event,0.,d[:,0])),
            violate=hit(event),harm=hit(d[:,0] < -EPS),trigger=hit(active))
        values.append(row)
        triggered=int(hit(active).sum())
        bad=int(hit(event&active).sum())
        g=np.sort(row["gain_mrad"])
        summary.append(dict(group=tag,profile=kind,method=method,parents=len(g),base_track=before[:,0].mean(),
            **{k:r.mean()for k,r in row.items()},changed=int(triggered),bad=int(bad),rate=bad/triggered if triggered else "",
            worst_mrad=g.min(),tail_mrad=g[:int(np.ceil(.05*len(g)))].mean(),
            different_commands=int((abs(seq[0,-1,:,:,0]-seq[1,-1,:,:,0])>EPS).any(1).sum()),
            **dict(zip(COST_NAMES[1:],d[:,1:].mean(0)))))
    for key in values[0]:
        # compare reports comparator minus first; positive denotes better unless it is just coverage.
        x,v=values[1][key],values[0][key]
        row=compare(tag,kind,"nominal",key,x,v,60)
        if key not in ("violate","harm"):
            row["gain"]=-row["gain"]
            row["low"],row["high"]=-row["high"],-row["low"]
            for a0,a1 in (("positive","negative"),("improved","harmed")):
                row[a0],row[a1]=row[a1],row[a0]
            row["tail"]=np.sort(x-v)[:int(np.ceil(.05*len(v)))].mean()
        comparisons.append(row)
    return summary,comparisons


def run():
    p.npred.setup()
    locked=read(LOCK)
    assert locked["signatures"]==signatures()
    nets={s:p.make("belief",s)for s in SEEDS}
    heads=gate()
    stamp=version()
    signatures0={}
    for tag,kind in CASES:
        file=DIR/f"{tag}_{kind}.npz"
        meta=file.with_suffix(".json")
        if not meta.exists():
            start=time.monotonic()
            v,h=build_visible(tag,kind),get(tag,kind,True)
            sel=output(tag,kind,0,locked)[0]["guard"]
            who=assign(tag)
            data={}
            for s in SEEDS:
                ix=np.flatnonzero(who==s)
                part=rollout(nets[s],heads,restrict(v,ix),restrict(h,ix),sel[ix])
                for k,q in part.items():
                    if k not in data:
                        data[k]=np.full((2,len(sel),*q.shape[2:]),np.nan,q.dtype)
                    data[k][:,ix]=q
            save(file,**data)
            write(meta,dict(source=stamp,data=sha(file),seconds=time.monotonic()-start))
        r=read(meta)
        assert r["source"]==stamp and r["data"]==sha(file)
        signatures0[meta.name]=sha(meta)
        print("locked",tag,kind,r["seconds"],flush=True)
    assert version()==stamp
    write(DIR/"all.json",dict(source=stamp,locked=signatures0))
    table,comparison=[],[]
    for tag,kind in CASES:
        rows,paired=evaluate(tag,kind,stamp)
        table+=rows
        comparison+=paired
    assert len(table)==24 and len(comparison)==60
    for key,rows in [("control",table),("control_pairs",comparison)]:
        export(B/"tables"/("adapt_"+key+".csv"),rows)
    write(B/"tables/controlled.json",dict(lock=sha(DIR/"all.json"),trials=24576,
        values=sha(B/"tables/adapt_control.csv"),tests=sha(B/"tables/adapt_control_pairs.csv")))
    print("done",len(table),len(comparison))


if __name__=="__main__":
    if sys.argv[1:]==["after"]:
        wait_stage("adaptforecast")
    run()
