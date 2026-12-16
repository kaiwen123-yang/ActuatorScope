"""AS-P13CS time-indexed software reserve. Simulation only, no device fallback.

No bus, device interface or assertion of real mechanical safety is present.
The simulated reserve is an exogenous open-loop schedule of setpoints and
gains, anchored to a particular issue slot. No last-action carry-over.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import os
import sys
import time

import numpy as np

from p13_direction import DirectionEngine, DirectionObserver
from p13_runtime import Observer, HERE, sim
from p13_run import TICKS, NS, CHUNK, data, configuration
from p13_data import SelectedPlant
from study import atomic, encode, digest, heartbeat

CUT=200
LOCK=177  # consumes slots 0...176 inclusive
METHODS=("exact","direction")
PROFILES=("ideal","clock","cap4","injected")
FIELDS=("register_ns","arm_ns","init_ns","prepare_ns","plan_ns","columns_ns","late_ns",
        "submit_ns","swap_ns","stage0","stage1","stage2","backlog_ns","injected_ns",
        "status","action","primary","preview","g0","prebook","committed_ns","pair",
        "swap0_ns","swap1_ns","swap2_ns")
now=time.perf_counter_ns


@dataclass(frozen=True)
class Slot:
    issue: int
    index: int
    target: float
    gain: float


def issue_plan(visible,committed,plan,gain,ref):
    """Measured nominal fit at release 176. No unreceived value can be passed."""
    assert visible.shape==(LOCK,8) and committed.shape==(240-LOCK,)
    u=np.concatenate((visible[:,0],committed))[None]
    # No hidden drive parameters. This is one fixed nominal mechanical model.
    p=sim.P0[None].copy()
    _,x,_=sim.simulate(sim.start(u),p,u[:,None])
    y,_,_=sim.simulate(x[:,0],p,plan[None],gain[None])
    eligible=(np.abs(plan).max(axis=1)<=.34)&(gain>=0.)&(gain<=.6)
    score=np.mean((y[0]-ref)**2,axis=1)
    ok=eligible&np.isfinite(score)
    if not ok.any():
        return []
    choice=int(np.where(ok,score,np.inf).argmin())
    return [Slot(t,choice,float(plan[choice,t]),float(gain[choice])) for t in TICKS]


class Register:
    """Time-tagged queue with a precommitted slot distinct from live offers."""
    def __init__(self,items):
        self.slots={}
        for box in items:
            if box.issue in self.slots or box.issue not in TICKS or not 0<=box.index<7:
                raise ValueError("duplicate or invalid slot")
            self.slots[box.issue]=box

    def observe(self,t,registered):
        # If the live process produces no on-time write, the untouched
        # precommitted slot remains available. No late write is replayed.
        box=self.slots.get(t)
        if box is not None and box.issue==t and registered<=0:
            return box.index,3,registered
        return -1,4,registered


def dispatch(t,reg,registered,offers,ready,charges,budget):
    """Charged lock validation and copy into a separate simulated command slot."""
    selected,tier,stamp=reg.observe(t,registered)
    # Offers are in publication order. Each has a time stamp and an
    # independent admission test. Rejected writes cannot replace the slot.
    swap=[]
    for j,(tag,action) in enumerate(offers):
        before=now()
        good=(tag==t and 0<=action<7)
        if good:
            token=(tag,int(action))
        spent=now()-before
        swap.append(spent)
        if good and ready[j]+spent<=0 and charges[j]+spent<=budget:
            selected,tier,stamp=token[1],2-j,ready[j]+spent
    return selected,tier,stamp,swap


def hold_until(limit):
    delay=limit-now()
    if delay>400000:
        time.sleep((delay-200000)/1.e9)
    while now()<limit:
        pass


def episode(engine,raw,i,method,panel,scheduled,profiles):
    n=len(profiles)
    stats=np.full((n,12,len(FIELDS)),np.nan)
    truth=np.full((n,200),np.nan)
    plant=SelectedPlant(raw,i,q=panel=="Q")
    rx=raw["rx"][i]
    plan,gain,ref=raw["plan"][i],raw["gain"][i],raw["ref"][i]
    paced=profiles==("paced",)
    # Relative origin is the first command issue, at time 240 ms.
    a=now()
    origin=a+64*NS
    items=issue_plan(rx[:LOCK].copy(),scheduled.copy(),plan,gain,ref)
    b=now()
    reg=Register(items)
    c=now()
    registered=c-origin
    ready_at=-40*NS
    if paced:
        hold_until(origin+ready_at)
    begin=now()
    klass=DirectionObserver if method=="direction" else Observer
    observer=klass(engine,rx[:CUT],plan,gain,ref,scheduled[CUT-LOCK:],CUT,events=False)
    init=now()-begin
    groups=[(list(range(n)),observer,plant,0,rx[CUT:],max(ready_at,registered))]
    for k,t in enumerate(TICKS):
        deadline=t*NS
        release=deadline-(17 if k else 40)*NS
        children=[]
        for ids,model,obj,last,received,previous_end in groups:
            if paced:
                hold_until(origin+release)
            offers=[]
            start=now()
            saved=model.reserve(t,last)
            ta=now()
            offers.append((t,saved))
            tb=now()
            simple=model.plan()
            tc=now()
            offers.append((t,simple))
            td=now()
            model.derivatives()
            te=now()
            if paced:
                hold_until(origin+deadline-NS)
            tf=now()
            primary=model.update(received)
            tg=now()
            offers.append((t,primary))
            th=now()
            prep=tb-start
            plan_ns=td-tb
            columns=te-td
            late=th-tf
            submit=tb-ta+td-tc+th-tg
            # Conditional branches share only observation-consistent state.
            # Never reuse an outcome after different actions or deadlines.
            outcomes={}
            for idx in ids:
                profile=profiles[idx]
                allowance=40 if not k else 4 if profile=="cap4" else 17
                # Diagnostic overload only, separate from the measured path.
                injected=22*NS if profile=="injected" and k==1+i%11 else 0
                charges=[prep+(init if k==0 else 0)+injected]
                charges.extend([charges[0]+plan_ns,charges[0]+plan_ns+columns+late])
                initial=max(release,previous_end)
                if paced:
                    stamps=(tb-origin,td-origin,th-origin)
                else:
                    f=initial+charges[1]+columns
                    stamps=(initial+charges[0],initial+charges[1],max(f,deadline-NS)+late)
                ready=tuple(x-deadline for x in stamps)
                j,status,stamp,swap=dispatch(t,reg,registered-deadline,offers,ready,charges,allowance*NS)
                if profile=="ideal":
                    j,status,stamp=primary,0,ready[2]
                stats[idx,k]=[b-a,c-b,init if not k else 0,prep,plan_ns,columns,late,
                              submit,sum(swap),*ready,initial-release,injected,status,j,primary,
                              simple,saved,reg.slots[t].index if t in reg.slots else -1,
                              stamp,model.pair,*swap]
                if status<4:
                    # Keep different backlog states separate after injection.
                    outcomes.setdefault((j,stamps[2]),[]).append(idx)
            if not outcomes:
                model.close()
                continue
            branches=[(model,obj)]+[(model.fork(),obj.fork()) for _ in range(len(outcomes)-1)]
            for ((action,end),members),(ctrl,system) in zip(outcomes.items(),branches):
                nxt,y=system.step(action)
                truth[members,t:t+len(y)]=y
                if k==11:
                    ctrl.close()
                else:
                    children.append((members,ctrl,system,action,nxt,end))
        groups=children
    return stats,truth


def verify():
    reg=Register([Slot(17,5,.1,0.)])
    assert reg.observe(0,-1)[:2]==(-1,4)
    assert reg.observe(17,1)[:2]==(-1,4)
    assert reg.observe(17,-1)[:2]==(5,3)
    fake=[(0,3),(17,2),(34,6)]
    assert dispatch(17,reg,-1,fake,(1,1,1),(2,2,2),17)[:2]==(5,3)
    assert dispatch(17,reg,-1,fake,(-1.e8,)*3,(1,1,1),1.e8)[:2]==(2,1)
    assert dispatch(0,reg,-1,fake,(1,1,1),(2,2,2),17)[:2]==(-1,4)


def run(args):
    verify()
    args.cut=CUT
    args.methods=METHODS
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    cfg=configuration(args)
    profiles=("paced",) if args.paced else PROFILES
    cfg.update(profiles=profiles,fields=FIELDS,thread_limit=os.getenv("OMP_THREAD_LIMIT","4"))
    for name in ("p13_safequeue.py","p13_direction.py","p13_direction.cpp"):
        cfg["code"][name]=sim.digest(HERE/name)
    job=dict(config=digest(encode(cfg)),status="running",panel=args.panel,parents=cfg["parents"])
    with heartbeat(out,job):
        path=out/"manifest.json"
        if path.exists() and sim.digest(path)!=job["config"]:
            raise ValueError("changed configuration; use a fresh directory")
        atomic(path,encode(cfg))
        engine=DirectionEngine(out/"build")
        sim._LIB=engine.lib.rollout
        raw=data(args.panel,cfg["parents"],LOCK,args.q_done)
        for i in (0,8,16,24):
            episode(engine,raw,i,"exact",args.panel,raw["committed"][i],("clock",))
        parts=[]
        for begin in range(0,len(raw["rx"]),CHUNK):
            path=out/f"batch_{begin:04d}.npz"
            done=path.with_suffix(".done")
            receipt=dict(config=job["config"],start=begin,exit=0)
            if done.exists():
                if not args.resume or json.loads(done.read_bytes())!=dict(receipt,sha=sim.digest(path)):
                    raise ValueError("invalid completion")
            else:
                start=now()
                rows=[]
                for i in range(begin,begin+CHUNK):
                    cases={}
                    for method in np.random.default_rng([13121604,i]).permutation(METHODS):
                        cases[method]=episode(engine,raw,i,method,args.panel,raw["committed"][i],profiles)
                    rows.append([cases[k] for k in METHODS])
                values={k:np.asarray([[x[j] for x in row] for row in rows])
                        for j,k in enumerate(("trace","truth"))}
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f,**values)
                path.with_suffix(".partial").replace(path)
                atomic(done,encode(dict(receipt,sha=sim.digest(path))))
                print(begin+CHUNK,"of",len(raw["rx"]),round((now()-start)*1.e-9,3),"s",flush=True)
            job["last_checkpoint"]=path.name
            parts.append(sim.digest(path))
        atomic(out/"frozen.json",encode(dict(job,status="frozen",exit=0,outputs=parts)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel",choices=("V","Q"),required=True)
    cli.add_argument("--q-done",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--paced",action="store_true")
    cli.add_argument("--resume",action="store_true")
    cfg=cli.parse_args()
    if cfg.paced and not cfg.pilot:
        cli.error("paced path must specify --pilot")
    run(cfg)
