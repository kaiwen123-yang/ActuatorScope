"""Matched 1 ms fresh feedback in ideal and real monotonic-clock host simulation."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns as ns
from unittest.mock import patch
import numpy as np
from p14_data import (WORK,ROOT,SPLITS,engine,pack,context,config,record,locked,now,fam,TICKS,
                      SelectedPlant,CUT,WIDTH)
from p14_native import module,Native,HEAD,MARGIN
from p13_safequeue import issue_plan,Register,hold_until,NS,LOCK
from p14_cause import verify_execution

NETWORKS=("fork","plain","gru","shift")
POLICIES=[("gn",0),("finite",12)]+[(k,12) for k in NETWORKS]+[
         (k,t) for t in (1,3) for k in NETWORKS[:3]]
NAMES=[k if limit in (0,12) else k+str(limit) for k,limit in POLICIES]
STAGES=("status","action","proposed","gn","preview","backup","registered",
        "debt_ns","gn_ready_ns","ready_ns","readout_ns","packet_ns","start_ns","slot_ns")
SEED=5101


def source(split,first,n):
    d,committed=pack(split,first,n)
    # Pre-commit only externally scheduled references. Reconstruct without rx.
    from p13_contact_menu import hp
    root,size=SPLITS[split]
    with patch.object(hp,"SEED",root),patch.object(hp,"SIZE",size):
        schedule=np.concatenate([hp.independent_design(i,root)[0] for i in range(first,first+n)])
    np.testing.assert_array_equal(schedule,d["rx"][:,:,0])
    np.testing.assert_array_equal(schedule[:,CUT:],committed)
    return d,schedule


def plant(d,i,root):
    obj=SelectedPlant(d,i)
    rng=np.random.default_rng([root,2,int(d["parent"][i]),i%8//2])
    obj.source=np.maximum.accumulate(np.arange(200)-rng.integers(1,4,200))
    obj.stale=np.diff(obj.source,prepend=-1)==0
    obj.stale[:3]=True
    obj.stale[3]=False
    obj.noise=rng.normal(0.,.15,(200,2))
    return obj


def make_engine(lib):
    e=engine()
    # Bind creation, score, fork, state update and destruction in the same binary.
    for name in ("p13_create","p13_drop","p13_copy","p13_reserve","p13_preview","p13_plan",
                 "p13_columns","p13_read","p13_update","rollout"):
        f=getattr(lib,name)
        other=getattr(e.lib,name)
        f.argtypes,f.restype=other.argtypes,other.restype
    e.lib=lib
    fam._LIB=lib.rollout
    return e


def propose(name,model,nets):
    if name=="finite":
        return model.engine.mapping.p14_finite(model.ptr)//7
    if name=="gn":
        return model.pair//7
    return nets[name].live(model)//7


def ideal(engine,d,i,schedule,nets,root):
    count=len(NAMES)
    tr=np.full((count,len(TICKS),len(STAGES)),-1,np.int64)
    y=np.full((count,200),np.nan)
    m=context(engine,d,i,schedule[CUT:])
    groups=[(list(range(count)),m,plant(d,i,root),0,d["rx"][i,CUT:])]
    for k,t in enumerate(TICKS):
        more=[]
        for ids,m,obj,last,rx in groups:
            m.prepare(t,last)
            gn=m.update(rx)
            actions={"gn":gn}
            by_action={}
            for idx in ids:
                method,limit=POLICIES[idx]
                name=method if k<limit else "gn"
                if name not in actions:
                    actions[name]=propose(name,m,nets)
                a=actions[name]
                tr[idx,k,:4]=[0,a,a,gn]
                by_action.setdefault(a,[]).append(idx)
            children=[(m,obj)]+[(m.fork(),obj.fork()) for _ in range(len(by_action)-1)]
            for (a,which),(model,system) in zip(by_action.items(),children):
                packet,segment=system.step(a)
                y[which,t:t+len(segment)]=segment
                if k==11:
                    model.close()
                else:
                    more.append((which,model,system,a,packet))
        groups=more
    assert np.isfinite(y).all()
    return tr,y


def paced(engine,d,i,schedule,nets,root,index):
    # Wall-time software submissions only. Nothing connects to a bus or device.
    method,limit=POLICIES[index]
    obj=plant(d,i,root)
    tr=np.full((len(TICKS),len(STAGES)),-1,np.int64)
    y=np.full(200,np.nan)
    rx,last=d["rx"][i,CUT:],0
    origin=ns()+64*NS
    reg=Register(issue_plan(d["rx"][i,:LOCK].copy(),schedule[LOCK:].copy(),
                         d["plan"][i],d["gain"][i],d["ref"][i]))
    registered=ns()
    hold_until(origin-40*NS)
    start=ns()
    with context(engine,d,i,schedule[CUT:]) as m:
        for k,t in enumerate(TICKS):
            deadline=origin+NS*t
            release=deadline-(17 if k else 40)*NS
            hold_until(release)
            begin=ns() if k else start
            # All fallback offers are bound to the current slot.
            g0=(t,m.reserve(t,last))
            ready0=ns()
            preview=(t,m.plan())
            ready1=ns()
            m.derivatives()
            hold_until(deadline-NS)
            packet_at=ns()
            gn=(t,m.update(rx))
            ready2=ns()
            live=k<limit
            if live:
                primary=(t,propose(method,m,nets))
                ready3=ns()
            else:
                primary=gn
                ready3=ready2
            a,tier,stamp=reg.observe(t,registered-deadline)
            tier+=1
            default=a
            for rank,(tag,action),ready in ((3,g0,ready0),(2,preview,ready1),(1,gn,ready2),(0,primary,ready3)):
                if tag==t and ready<=deadline:
                    a,tier,stamp=action,rank,ready-deadline
            tr[k]=[tier,a,primary[1],gn[1],preview[1],g0[1],default,begin-release,
                   ready2-deadline,ready3-deadline,ready3-ready2,ready2-packet_at,packet_at-deadline,stamp]
            if tier==5:
                break
            hold_until(deadline)
            last=a
            rx,segment=obj.step(a)
            y[t:t+len(segment)]=segment
    return tr,y


def confirm(d,tr,y):
    action=tr[:,:,:,1].copy()
    failure=(action<0).any(-1)
    assert np.array_equal(failure,~np.isfinite(y).all(-1))
    if not failure.any():
        verify_execution(d,action,y)
    else:
        # Never synthesize unissued control. Verify the issued prefix alone.
        for i,j in np.ndindex(failure.shape):
            ref=SelectedPlant(d,i)
            for k,t in enumerate(TICKS):
                if action[i,j,k]<0:
                    assert np.isnan(y[i,j,t:]).all()
                    break
                _,seg=ref.step(int(action[i,j,k]))
                np.testing.assert_array_equal(seg,y[i,j,t:t+len(seg)])


def run(version,profile,shard,parts,pilot,split="eval"):
    assert version in ("approx","exact") and split=="eval"
    total=128 if profile=="ideal" else 32
    assert total%(parts*4)==0 and 0<=shard<parts
    folder=WORK/"runs"/version/profile
    start=total//parts*shard
    stop=start+(4 if pilot else total//parts)
    path=folder/f"worker_{shard}"
    with locked(path):
        models=WORK/("models" if version=="approx" else "exact")
        meta=json.loads((models/"final.done").read_text())
        assert meta["exit"]==0
        lib=module()
        dev=make_engine(lib)
        nets={k:Native(lib,k,SEED,models) for k in NETWORKS}
        root=SPLITS[split][0]
        cfg=dict(version=version,profile=profile,split=split,base=config(split),seed=SEED,
                source={p.name:fam.digest(p) for p in (HEAD,Path(__file__),ROOT/"tools/p14_native.py",
                   HEAD.with_name("p13_safequeue.py"),HEAD.with_name("p14_cause.py"))},
                networks={k:v.sha for k,v in nets.items()},margin=MARGIN,
                methods=NAMES,labels=list(STAGES),noise=root,parents=total,parts=parts,
                thread_limit=os.getenv("OMP_THREAD_LIMIT","4"),hardware=False)
        first_run=True
        for first in range(start,stop,4):
            dest=folder/f"part_{first:04d}.npz"
            done=dest.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(config=cfg,first=first,sha=fam.digest(dest),exit=0)
                continue
            d,u=source(split,first,4)
            if first_run and profile=="paced":
                for j in range(len(NAMES)):
                    paced(dev,d,0,u[0],nets,root,j)
            first_run=False
            begin=ns()
            group=[]
            for i in range(32):
                record(path/"heartbeat.json",dict(first=first,row=i,updated=now()))
                if profile=="ideal":
                    row=ideal(dev,d,i,u[i],nets,root)
                else:
                    order=np.random.default_rng([14121603,first*8+i]).permutation(len(NAMES))
                    scheduled={j:paced(dev,d,i,u[i],nets,root,int(j)) for j in order}
                    row=tuple(map(np.stack,zip(*(scheduled[j] for j in range(len(NAMES))))))
                group.append(row)
            trace,y=map(np.stack,zip(*group))
            confirm(d,trace,y)
            cost=1000*np.sqrt(((y-d["ref"][:,None])**2).mean(-1))
            np.savez(dest,trace=trace,y=y,ref=d["ref"],cost=cost)
            record(done,dict(config=cfg,first=first,sha=fam.digest(dest),exit=0))
            print(profile,version,first+4,"seconds",round((ns()-begin)/1.e9,2),
                   "completed",int(np.isfinite(cost).sum()),"of",cost.size,flush=True)
        record(path/("pilot.done" if pilot else "final.done"),dict(config=cfg,shard=shard,exit=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version",choices=("approx","exact"))
    parser.add_argument("profile",choices=("ideal","paced"))
    parser.add_argument("shard",type=int)
    parser.add_argument("parts",type=int)
    parser.add_argument("--pilot",action="store_true")
    run(**vars(parser.parse_args()))
