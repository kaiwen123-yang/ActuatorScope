"""AS-P13C. Timed offline rolling control, validation or Q development only.

Shared computation is restricted to identical executed prefixes within a
single method. As soon as two timing policies disagree they have distinct
plant and observer continuations. No hardware or GPU I/O.
"""
import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import FunctionType

import numpy as np

from p13_runtime import Engine, Observer, FLAGS, SOURCE, LEGACY, sim, HERE
from p13_data import SelectedPlant
from study import atomic, encode, digest, heartbeat

sys.path.insert(0,str(HERE.parents[1]))
NS=10**6
TICKS=tuple(range(0,200,17))
METHODS={
    "G0_49":(1,False,False,False),
    "old4_49":(4,False,False,False),
    "GN1_49":(1,True,False,False),
    "GN4_7":(4,True,False,True),
    "GN4_49":(4,True,False,False),
    "signed1_49":(1,True,True,False),
    "signed4_49":(4,True,True,False)}
PROFILES=("ideal","clock","cap4")
FIELDS=("stage0_ns","stage1_ns","stage2_ns","last_ns","service_ns","backlog_ns",
        "ready0_ns","ready1_ns","ready2_ns","status","action","backup","preview",
        "best","pair","nominal_pair")
CHUNK=32


def data(panel,n,cut,q_done):
    if panel=="Q":
        from tools.risk12.repeat import q_batch, Numpy
        from tools.risk12.core import array_sha
        master=json.loads(q_done.read_bytes())
        assert master["exit"]==0 and n in (8,256) and len(master["blocks"])==32
        parts=[]
        for i,row in enumerate(master["blocks"][:n//8]):
            ids=np.arange(i*8,i*8+8)
            assert row["Q"]==ids.tolist() and row["exit"]==0
            d=q_batch(sim,ids)
            assert array_sha(d["rx"],d["plan"],d["gain"],1000*d["ref"])==row["inputs"]
            parts.append(d)
        raw={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        generate=FunctionType(sim.design.__code__,dict(vars(sim),np=Numpy()))
    else:
        assert panel=="V" and n in (4,128)
        d=sim.load("validation",private=True)
        raw={k:v[:8*n] for k,v in d.items()}
        generate=sim.design
    schedule=[]
    for i in range(n):
        u,_,ref,_,_,_,rotation=generate(512+i)
        sl=slice(i*8,i*8+8)
        np.testing.assert_array_equal(raw["rx"][sl,:,0],u)
        if i%4==3:
            prefix=raw["rx"][sl].copy()
            prefix[:,177:,1]=1.e6
            a,g=sim.menus(ref,4,prefix,0.,rotation)
            np.testing.assert_array_equal(a,raw["plan"][sl])
            np.testing.assert_array_equal(g,raw["gain"][sl])
        schedule.append(u[:,cut:])
    raw["committed"]=np.concatenate(schedule)
    return raw


def active_tier(times,durations,budget):
    # tier 0: full. tier 1: raw forecast with previous weights.
    # tier 2: single-hypothesis anchor menu. tier 3: no output.
    for tier in range(3):
        if times[2-tier]<=0 and durations[2-tier]<=budget:
            return tier
    return 3


def episode(engine,raw,i,panel,cut,name,inject=None):
    count=len(PROFILES)
    trace=np.full((count,len(TICKS),len(FIELDS)),np.nan)
    truth=np.full((count,200),np.nan)
    modes,gn,signed,seven=METHODS[name]
    plant=SelectedPlant(raw,i,q=panel=="Q")
    start=-(240-cut)*NS
    now=time.perf_counter_ns
    a=now()
    model=Observer(engine,raw["rx"][i,:cut],raw["plan"][i],raw["gain"][i],raw["ref"][i],
                   raw["committed"][i],cut,modes=modes,gn=gn,signed=signed,seven=seven,events=False)
    init=now()-a
    groups=[(list(range(count)),model,plant,0,raw["rx"][i,cut:],start)]
    for k,t in enumerate(TICKS):
        following=[]
        deadline=t*NS
        release=deadline-17*NS if k else start
        for which,m,obj,last,rx,end in groups:
            ta=now()
            queue=[(t,m.reserve(t,last))]
            t0=now()
            queue.append((t,m.plan()))
            t1=now()
            m.derivatives()
            t2=now()
            # The real received suffix first becomes visible here.
            tb=now()
            queue.append((t,m.update(rx)))
            tc=now()
            s0=t0-ta+(0 if k else init)
            s1=t1-t0
            s2=t2-t1
            late=tc-tb
            if inject is not None:
                s0+=inject[k][0]*NS
                late+=inject[k][1]*NS
            begin=max(release,end)
            ready=begin+s0+s1+s2
            finish=max(deadline-NS,ready)+late
            durations=(s0,s0+s1,s0+s1+s2+late)
            times=(begin+s0-deadline,begin+s0+s1-deadline,finish-deadline)
            # Count excess solver work in the next release, even when a
            # provisional result has already met the current deadline.
            split={}
            for pid in which:
                budget=(240-cut if not k else (4 if pid==2 else 17))*NS
                tier=0 if pid==0 else active_tier(times,durations,budget)
                action=-1 if tier==3 else queue[2-tier][1]
                assert all(tag==t for tag,_ in queue)
                trace[pid,k]=[s0,s1,s2,late,durations[2],begin-release,*times,tier,
                              action,queue[0][1],queue[1][1],queue[2][1],m.pair,m.indices[1]]
                if tier!=3:
                    split.setdefault(action,[]).append(pid)
            if not split:
                m.close()
                continue
            # Clone at the observation boundary only. No future branch
            # borrows updates from a previously predicted trajectory.
            arms=[(m,obj)]+[(m.fork(),obj.fork()) for _ in range(len(split)-1)]
            for (action,ids),(child,source) in zip(split.items(),arms):
                received,y=source.step(action)
                truth[ids,t:t+len(y)]=y
                if k+1==len(TICKS):
                    child.close()
                else:
                    following.append((ids,child,source,action,received,finish))
        groups=following
    assert np.isfinite(truth[0]).all()
    return trace, truth


def compute(engine,raw,cfg,offset):
    rows=[]
    for i in range(offset,offset+CHUNK):
        names=cfg["methods"]
        order=np.random.default_rng([13121603,i]).permutation(len(names))
        staging={}
        for m in order:
            staging[m]=episode(engine,raw,i,cfg["panel"],cfg["cut"],names[m])
        rows.append([staging[m] for m in range(len(names))])
    keys=("trace","truth")
    return {key:np.asarray([[a[j] for a in row] for row in rows]) for j,key in enumerate(keys)}


def configuration(args):
    sources=[SOURCE,LEGACY,sim.SRC,Path(sim.__file__),Path(__file__),HERE/"p13_runtime.py",
             HERE/"p13_data.py", Path(sys.modules["p11_physics"].__file__)]
    if args.panel=="Q":
        from tools.risk12 import repeat, core
        sources.extend((Path(repeat.__file__),Path(core.__file__)))
    n=(8 if args.pilot else 256) if args.panel=="Q" else (4 if args.pilot else 128)
    return dict(panel=args.panel,parents=n,input=sim.digest(
                args.q_done if args.panel=="Q" else sim.WORK/"validation.npz"),
                code={p.name:sim.digest(p) for p in sources},cut=args.cut,
                methods=list(args.methods),profiles=list(PROFILES),fields=list(FIELDS),
                flags=FLAGS,threads=4,python=platform.python_version(),numpy=np.__version__,
                compiler=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip(),
                feedback="synthetic",hardware=False,calibration=False)


def run(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    cfg=configuration(args)
    job=dict(status="running",parents=cfg["parents"],config=digest(encode(cfg)),panel=cfg["panel"],
             cut=cfg["cut"],methods=cfg["methods"])
    with heartbeat(out,job):
        manifest=out/"manifest.json"
        if manifest.exists() and sim.digest(manifest)!=job["config"]:
            raise ValueError("changed experiment; use a fresh run directory")
        atomic(manifest,encode(cfg))
        engine=Engine(out/"build")
        sim._LIB=engine.lib.rollout
        raw=data(args.panel,cfg["parents"],args.cut,args.q_done)
        for i in (0,9,18,27):
            episode(engine,raw,i,args.panel,args.cut,"signed4_49")
        print("verified scheduler, initialized control workers",flush=True)
        names=[]
        for start in range(0,cfg["parents"]*8,CHUNK):
            path=out/f"batch_{start:04d}.npz"
            marker=path.with_suffix(".done")
            tag=dict(config=job["config"],start=start,exit=0)
            if marker.exists():
                if not args.resume or json.loads(marker.read_bytes())!=dict(tag,sha=sim.digest(path)):
                    raise ValueError("invalid completion")
            else:
                begin=time.monotonic()
                values=compute(engine,raw,cfg,start)
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f,**values)
                path.with_suffix(".partial").replace(path)
                atomic(marker,encode(dict(tag,sha=sim.digest(path))))
                print("verified",start+CHUNK,"/",cfg["parents"]*8,
                      "elapsed per group",round(time.monotonic()-begin,3),flush=True)
            names.append(sim.digest(path))
            job["last_checkpoint"]=path.name
        atomic(out/"frozen.json",encode(dict(job,status="frozen",outputs=names,exit=0)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--panel",choices=("V","Q"),required=True)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--q-done",type=Path)
    cli.add_argument("--cut",type=int,choices=(200,223),required=True)
    cli.add_argument("--methods",nargs="+",choices=tuple(METHODS),default=list(METHODS))
    cli.add_argument("--resume",action="store_true")
    opts=cli.parse_args()
    if opts.panel=="Q" and not opts.q_done:
        cli.error("provide P12Q Q.done for verification")
    run(opts)
