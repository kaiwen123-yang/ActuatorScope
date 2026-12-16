"""Timed 49-way software queue. Monotonic wall clock, no device interface."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter_ns as timer
import numpy as np
import torch
from p13_menu_views import OUT,pack,tag
from p13_views import Engine,Observer,fam,record,now,locked
from p13_data import SelectedPlant
from p13_safequeue import LOCK,CUT,TICKS,NS,Register,hold_until,issue_plan,verify
from p13_mismatch import readers,io,signature
from fork.p13_model import encode_inputs,costs

NETS=("bridge","plain","rnn","anchor")
METHODS=("gn1","signed1","gn8","signed8","bridge1","bridge8","plain8","rnn8","anchor8")
FIELDS=("rx","A","B","innovation","base","events","weight")
WORK=OUT/"paced"


def clone_pending(m):
    # Distinct copy kept only for the early forecast. The persistent observer
    # consumes every packet exactly once, when actually available.
    assert m._phase=="derivatives" and not m.ready and m.ptr
    other=copy(m)
    other.indices=m.indices.copy()
    other.ptr=m.lib.p13_copy(m.ptr)
    return other


def select(model,rx,target,net):
    selected=model.update(rx)
    if net is not None:
        f=model.features()
        x=encode_inputs({k:torch.as_tensor(f[k][None],dtype=torch.float32) for k in FIELDS})
        d,w=net(*x)
        score=costs(x[2],d,w,torch.as_tensor(target[None],dtype=torch.float32))
        selected=int(score.argmin())//7
    return selected


def early_packets(issued,visible):
    # Only scheduled commands are allowed in the last seven, as yet unseen slots.
    x=np.zeros((len(issued),8))
    x[:,0]=issued
    x[:,4]=1.
    assert len(visible)==len(x)-7
    x[:-7]=visible
    return x


def episode(engine,d,i,scheduled,method,nets):
    name,lead=method[:-1],int(method[-1])
    net=nets.get(name)
    assert net is not None or name in ("gn","signed")
    plant=SelectedPlant(d,i)
    rx,plan,gain,ref=(d[k][i] for k in ("rx","plan","gain","ref"))
    output=np.full(200,np.nan)
    trace=np.full((12,9),-1,dtype=np.int64)
    origin=timer()+64*NS
    reg=Register(issue_plan(rx[:LOCK].copy(),scheduled[LOCK:].copy(),plan,gain,ref))
    registered=timer()
    hold_until(origin-40*NS)
    first=timer()
    with Observer(engine,rx[:CUT],plan,gain,ref,scheduled[CUT:],cut=CUT,signed=name!="gn",
                  events=net is not None) as m:
        last,received=0,rx[CUT:]
        for k,t in enumerate(TICKS):
            deadline=origin+t*NS
            release=deadline-(17 if k else 40)*NS
            hold_until(release)
            start=timer() if k else first
            offers=[]
            def submit(j):
                assert 0<=j<7
                offers.append((t,int(j)))
                return timer()
            g0=submit(m.reserve(t,last))
            preview=submit(m.plan())
            m.derivatives()
            target=1000*ref[np.minimum(199,t+np.arange(200))]
            issued=scheduled[CUT:] if k==0 else plan[last,t-17:t]
            if lead==8:
                with clone_pending(m) as temp:
                    hold_until(deadline-8*NS)
                    begin=timer()
                    partial=early_packets(issued,received[:-7])
                    candidate=select(temp,partial,target,net)
                    ready=submit(candidate)
                hold_until(deadline-NS)
                m.update(received)
            else:
                hold_until(deadline-NS)
                begin=timer()
                candidate=select(m,received,target,net)
                ready=submit(candidate)
            finish=timer()
            # Distinct phase tags, three offers in actual submission order.
            # This is a simulated queue. No command is emitted to a device.
            action,tier,stamp=reg.observe(t,registered-deadline)
            for j,(offer,end) in enumerate(zip(offers,(g0,preview,ready))):
                if offer[0]==t and end<=deadline:
                    action,tier,stamp=offer[1],2-j,end-deadline
            trace[k]=[tier,action,candidate,start-release,begin-deadline,ready-deadline,
                      ready-begin,finish-deadline,stamp]
            if tier==4:
                break
            hold_until(deadline)
            received,y=plant.step(action)
            output[t:t+len(y)]=y
            last=action
    return trace,output


def confirm(d,i,trace,y):
    # Post-episode recomputation, outside the charged loop.
    actual=SelectedPlant(d,i)
    for k,t in enumerate(TICKS):
        j=int(trace[k,1])
        if j<0:
            assert np.isnan(y[t:]).all()
            return
        _,segment=actual.step(j)
        np.testing.assert_array_equal(y[t:t+len(segment)],segment)


@torch.inference_mode()
def run(shard):
    torch.set_num_threads(1)
    verify()
    folder=WORK/str(shard)
    sig=dict(methods=METHODS,source=tag("repeat"),fit=signature(),driver=fam.digest(Path(__file__)),
             queue=fam.digest(Path(sys.modules["p13_safequeue"].__file__)),seed=5101,shard=shard,
             parents=8,hardware=False,absolute_clock=True,threads=4)
    with locked(folder),readers():
        engine=Engine(folder/"build")
        fam._LIB=engine.lib.rollout
        nets={name:io.restore(name,5101)[0] for name in NETS}
        d,commit=pack(shard*8,8,"repeat")
        from p13_contact_menu import hp
        from unittest.mock import patch
        with patch.object(hp,"SEED",13121652),patch.object(hp,"SIZE",4096):
            scheduled=np.concatenate([hp.independent_design(pid,13121652)[0] for pid in range(8*shard,8*shard+8)])
        np.testing.assert_array_equal(scheduled,d["rx"][:,:,0])
        np.testing.assert_array_equal(scheduled[:,CUT:],commit)
        for name in METHODS:
            episode(engine,d,0,scheduled[0],name,nets)
        for i in range(64):
            ix=shard*64+i
            path=folder/f"segment_{ix:03d}.npz"
            done=path.with_suffix(".done")
            cfg=json.loads(json.dumps(sig))
            if done.exists():
                assert json.loads(done.read_text())==dict(config=cfg,index=ix,sha=fam.digest(path),exit=0)
                continue
            record(folder/"heartbeat.json",dict(index=ix,updated=now()))
            order=np.random.default_rng([13121703,ix]).permutation(len(METHODS))
            cache={}
            for j in order:
                cache[j]=episode(engine,d,i,scheduled[i],METHODS[j],nets)
                confirm(d,i,*cache[j])
            tr,y=map(np.stack,zip(*(cache[j] for j in range(len(METHODS)))))
            rms=1000*np.sqrt(((y-d["ref"][i])**2).mean(-1))
            np.savez(path,trace=tr,rms=rms,y=y,ref=d["ref"][i])
            record(done,dict(config=cfg,index=ix,sha=fam.digest(path),exit=0))
            if (i+1)%4==0:
                print(shard,i+1,"last primary counts",(tr[:,:,0]==0).sum(1),flush=True)
        record(folder/"final.done",dict(config=sig,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("shard",type=int,choices=range(4))
    run(cli.parse_args().shard)
