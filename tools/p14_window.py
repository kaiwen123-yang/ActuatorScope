"""Paired fit-window diagnostic with all arms interleaved on an absolute clock."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns as ns
import numpy as np
from p14_runner import (source,plant,issue_plan,Register,hold_until,NS,LOCK,TICKS,
    WORK,ROOT,record,locked,now,make_engine,module,Native,confirm,fam,HEAD,SEED,config)
from p13_runtime import Observer
from p14_tables import hash_file

METHODS=("gn","fork","plain","gru")
CUTS=(177,200)
DEST=WORK/"windows"
FIELDS=("tier","action","proposed","gn","preview","backup","registered",
        "debt_ns","ready_ns","head_ns","packet_time_ns","stamp_ns","started_ns")
ROOT_SEED=14121652


def run_one(e,d,u,i,cut,name,nets,timed):
    # Always register after receipt of slot 176 and use the same absolute deadline.
    obj=plant(d,i,ROOT_SEED)
    rx=d["rx"][i]
    assert cut in CUTS
    y=np.full(200,np.nan)
    trace=np.full((12,len(FIELDS)),-1,np.int64)
    origin=ns()+64*NS
    reg=Register(issue_plan(rx[:LOCK].copy(),u[LOCK:].copy(),d["plan"][i],d["gain"][i],d["ref"][i]))
    registered=ns()
    prep=origin-(240-cut)*NS
    if timed:
        hold_until(prep)
    first=ns()
    last=0
    received=rx[cut:]
    with Observer(e,rx[:cut],d["plan"][i],d["gain"][i],d["ref"][i],u[cut:],
                  cut=cut,signed=False,events=False) as m:
        for k,t in enumerate(TICKS):
            deadline=origin+t*NS
            release=deadline-17*NS if k else prep
            if timed:
                hold_until(release)
            start=ns() if k else first
            backup=(t,m.reserve(t,last))
            t0=ns()
            preview=(t,m.plan())
            t1=ns()
            m.derivatives()
            if timed:
                hold_until(deadline-NS)
            packet=ns()
            gn=(t,m.update(received))
            t2=ns()
            if name=="gn":
                primary,t3=gn,t2
            else:
                primary=(t,nets[name].live(m)//7)
                t3=ns()
            a,tier,stamp=reg.observe(t,registered-deadline)
            tier+=1
            fallback=a
            for rank,(tag,action),ready in ((3,backup,t0),(2,preview,t1),(1,gn,t2),(0,primary,t3)):
                if tag==t and (not timed or ready<=deadline):
                    a,tier,stamp=action,rank,ready-deadline
            trace[k]=[tier,a,primary[1],gn[1],preview[1],backup[1],fallback,start-release,
                     t3-deadline,t3-t2,t3-packet,stamp,packet-deadline]
            if tier==5:
                break
            if timed:
                hold_until(deadline)
            last=a
            received,part=obj.step(a)
            y[t:t+len(part)]=part
    return trace,y


def run(shard):
    dest=DEST/str(shard)
    with locked(dest):
        lib=module()
        e=make_engine(lib)
        nets={k:Native(lib,k,SEED,WORK/"exact") for k in METHODS[1:]}
        cfg=dict(root=ROOT_SEED,split=config("eval"),cuts=list(CUTS),methods=list(METHODS),
                 fields=list(FIELDS),models={k:n.sha for k,n in nets.items()},
                 sha={p.name:fam.digest(p) for p in (Path(__file__),HEAD,ROOT/"tools/p14_runner.py",
                         ROOT/"tools/p14_native.py",HEAD.with_name("p13_safequeue.py"))},
                 shard=shard,seed=SEED,hardware=False,thread_limit=os.getenv("OMP_THREAD_LIMIT","4"))
        d,u=source("eval",8*shard,8)
        for cut in CUTS:
            for name in METHODS:
                run_one(e,d,u[0],0,cut,name,nets,True)
        for profile in ("paced","early_ideal"):
            timed=profile=="paced"
            for offset in range(0,64,8):
                first=64*shard+offset
                path=dest/f"{profile}_{first:03d}.npz"
                mark=path.with_suffix(".done")
                tag=dict(config=cfg,first=first,profile=profile,exit=0)
                if mark.exists():
                    assert json.loads(mark.read_text())==dict(tag,sha=hash_file(path))
                    continue
                cuts=CUTS if timed else (177,)
                episodes=[]
                for i in range(offset,offset+8):
                    record(dest/"heartbeat.json",dict(row=64*shard+i,profile=profile,time=now()))
                    # All arms randomized inside the same trajectory.
                    ids=np.random.default_rng([14121677,64*shard+i]).permutation(len(cuts)*4)
                    arms={j:run_one(e,d,u[i],i,cuts[j//4],METHODS[j%4],nets,timed) for j in ids}
                    ordered=[arms[j] for j in range(len(ids))]
                    episodes.append(tuple(map(np.stack,zip(*ordered))))
                tr,y=map(np.stack,zip(*episodes))
                small={k:d[k][offset:offset+8] for k in ("parent","plan","params","cut","gain","rx","ref")}
                confirm(small,tr,y)
                rms=1000*np.sqrt(np.mean((y-small["ref"][:,None])**2,-1))
                np.savez(path,trace=tr,rms=rms,y=y,ref=small["ref"])
                record(mark,dict(tag,sha=hash_file(path)))
                print(shard,profile,first+8,"checked",rms.size,flush=True)
        record(dest/"final.done",dict(config=cfg,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("shard",type=int,choices=range(4))
    run(cli.parse_args().shard)
