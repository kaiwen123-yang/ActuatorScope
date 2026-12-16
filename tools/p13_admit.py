"""High-load admission test. Reserve the late GN4 update instead of starting overdue work."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from p13_fast import paced,sec,readout,Observer,costs
from p13_paced import (timer,NS,hold_until,issue_plan,Register,SelectedPlant,LOCK,CUT,
                       clone_pending,early_packets,TICKS,fam)

METHODS=("gn","always","bridge","plain","rnn","secant")
NETS=("bridge","plain","rnn")
WORK=sec.WORK/"admission"


def fingerprint():
    paths=(Path(__file__),Path(paced.__file__),Path(__file__).with_name("p13_fast.py"))
    return hashlib.sha256((sec.signature()+"".join(fam.digest(p) for p in paths)).encode()).hexdigest()


def episode(engine,d,i,scheduled,method,nets):
    net=nets.get("bridge" if method=="always" else method)
    plant=SelectedPlant(d,i)
    rx,plan,gain,ref=(d[k][i] for k in ("rx","plan","gain","ref"))
    output=np.full(200,np.nan)
    trace=np.full((12,11),-1,dtype=np.int64)
    origin=timer()+64*NS
    reg=Register(issue_plan(rx[:LOCK].copy(),scheduled[LOCK:].copy(),plan,gain,ref))
    registered=timer()
    hold_until(origin-40*NS)
    first=timer()
    with Observer(engine,rx[:CUT],plan,gain,ref,scheduled[CUT:],cut=CUT,signed=False,
                  events=net is not None) as m:
        last,received=0,rx[CUT:]
        for k,t in enumerate(TICKS):
            deadline=origin+t*NS
            release=deadline-(17 if k else 40)*NS
            hold_until(release)
            start=timer() if k else first
            offers=[]
            def post(status,action):
                assert 0<=action<7
                offers.append((t,int(action),status,timer()))
            post(3,m.reserve(t,last))
            post(2,m.plan())
            m.derivatives()
            # Both policies are allowed the same last 10 of 17 arrivals
            # available 8ms before release. Secant-only can start later,
            # but deliberately never accesses more input.
            margin=deadline-timer()
            attempted=method=="always" or (method!="gn" and margin>=(4 if method=="secant" else 8)*NS)
            candidate=-1
            duration=0
            if attempted:
                hold_until(deadline-8*NS)
                begin=timer()
                with clone_pending(m) as early:
                    commands=scheduled[CUT:] if k==0 else plan[last,t-17:t]
                    early.update(early_packets(commands,received[:-7]))
                    x=readout(early.features())
                    if net is None:
                        delta=12.*torch.tanh(x[4].sum(-1).reshape(1,4,49,20)/12.)
                        w=x[3]
                    else:
                        delta,w=net(*x)
                    goal=1000*ref[np.minimum(t+np.arange(200),199)]
                    bill=costs(x[2],delta,w,torch.as_tensor(goal[None],dtype=torch.float32))
                    candidate=int(bill.argmin())//7
                    post(0,candidate)
                    duration=offers[-1][-1]-begin
            hold_until(deadline-NS)
            fresh=m.update(received)
            post(0 if method=="gn" else 1,fresh)
            finish=timer()
            # Prefer the eligible neural action. If it misses, the newest
            # physics output is usable only if it actually arrived in time.
            action,tier,stamp=reg.observe(t,registered-deadline)
            tier+=1
            for tag,choice,rank,end in offers:
                if tag==t and end<=deadline and rank<tier:
                    action,tier,stamp=choice,rank,end-deadline
            trace[k]=[tier,action,candidate,start-release,margin,int(attempted),duration,
                      finish-deadline,stamp,fresh,offers[2][-1]-deadline]
            if tier==5:
                break
            hold_until(deadline)
            received,y=plant.step(action)
            output[t:t+len(y)]=y
            last=action
    return trace,output


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("shard",type=int,choices=range(4))
    with patch.multiple(paced,episode=episode,NETS=NETS,METHODS=METHODS,readers=sec.readers,
                        signature=fingerprint,WORK=WORK):
        paced.run(cli.parse_args().shard)
