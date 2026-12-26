"""Finite controller evaluation coupled to completed, verified R38 fits."""
import fcntl
import os
import sys
import json
import time
import subprocess as sp
from pathlib import Path
import shutil
from collections import Counter

from core38 import D, SRC, LOOP, DOC, SEEDS, read, write, sha, signed
from queue38 import available, receipt, hashout

C = D/"control"
TRACE = C/"traces"
LOGS = C/"logs"
RECEIPTS = C/"receipts"
for f in (TRACE,LOGS,RECEIPTS):
    f.mkdir(exist_ok=True)


def plan():
    import planner38 as m
    from model38 import METHODS
    g = {}
    for method,seeds in m.METHODS.items():
        for seed in seeds:
            for lag in [4,0]:
                for rule in m.RULES:
                    main = lag==4 and rule=="mean"
                    include = method in m.PANEL or main
                    # Extra placements identify the urgency of reading the most recent packets.
                    if rule=="mean" and method in ("blind","plain","full","equal","cloud","weighted","port"):
                        include = True
                    if not include:
                        continue
                    base = "joint" if method=="blind" else method
                    after = f"train_{seed}_{METHODS.index(base)}_{base}" if base in METHODS else None
                    k = f"{method}_{seed}_{lag}_{rule}"
                    tags = [*LOOP]
                    if method=="joint" and lag==4:
                        tags.extend(["risk1","risk2"])
                    g[k] = dict(method=method,seed=seed,lag=lag,rule=rule,after=after,tags=tags)
    write(DOC/"loops.json",g)
    print("jobs",len(g),"evaluations",sum(len(v["tags"])for v in g.values()))


def files(key,job):
    for tag in job["tags"]:
        for suffix in [".json",".npz","_ledger.npz"]:
            yield TRACE/(tag+"_"+key+suffix)


def source():
    return signed(*[SRC/p for p in ["loop_queue38.py","planner38.py","episode38.py","closed38.py",
                                     "core38.py","model38.py","predict38.py","plant38.py"]],DOC/"loops.json")


def stamp(k):
    return RECEIPTS/(k+".json")


def state(k):
    return read(stamp(k))["status"] if stamp(k).is_file() else "pending"


def digest(key,job):
    return {p.name:sha(p)for p in files(key,job) if p.is_file()}


def verify(g,src):
    counts = Counter()
    for k,v in g.items():
        r = read(stamp(k))
        assert r["status"]=="ok" and r["code"]==src and r["job"]==v
        assert r["files"]==digest(k,v) and len(r["files"])==len(v["tags"])*3
        if v["after"]:
            parent = receipt(v["after"])
            assert r["parent"]==sha(parent) and read(parent)["end"]<=r["start"]
        for tag in v["tags"]:
            p = read(TRACE/f"{tag}_{k}.json")
            assert p["trajectory"]==r["files"][tag+"_"+k+".npz"]
            assert p["ledger"]==r["files"][tag+"_"+k+"_ledger.npz"]
            counts[tag]+=1
    print(len(g),dict(counts),flush=True)
    write(C/"loop_ok.json",dict(jobs=len(g),runs=counts,files=3*sum(counts.values()),source=src,
          receipts={k:sha(stamp(k))for k in g}))


def execute(g,slots,retry):
    lock = (C/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    src = source()
    pending = []
    active = {}
    bad = set()
    # Earliest available model, then multiple arms of the same controller rule.
    for k,v in sorted(g.items(),key=lambda kv:(kv[1]["seed"],-kv[1]["lag"],kv[1]["rule"]!="mean",kv[0])):
        s = state(k)
        if s=="ok":
            r = read(stamp(k))
            assert r["job"]==v and r["code"]==src and r["files"]==digest(k,v)
        else:
            if s!="pending":
                if s=="running" and Path("/proc",str(read(stamp(k))["pid"])).is_dir():
                    raise RuntimeError("worker active: "+k)
                if retry:
                    stamp(k).rename(stamp(k).with_suffix(f".old{time.time_ns()}.json"))
                else:
                    bad.add(k)
                    continue
            pending.append(k)
    while pending or active:
        for k,(proc,fd,r) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            fd.close()
            del active[k]
            r.update(end=time.time(),rc=rc,files=digest(k,g[k]))
            success = rc==0 and len(r["files"])==3*len(g[k]["tags"]) and src==source()
            r["status"] = "ok" if success else "error"
            write(stamp(k),r)
            if not success:
                bad.add(k)
            print(k,r["status"],round(r["end"]-r["start"],2),flush=True)
        if pending and len(active)<slots:
            ram,gpu,space = available()
            if min(ram,gpu)>16500 and space>45000:
                for k in pending[:]:
                    job = g[k]
                    owner = job["after"]
                    prior = ""
                    if owner:
                        p = receipt(owner)
                        up = read(p) if p.exists() else {}
                        if up.get("status")!="ok":
                            if up.get("status") in ("error","blocked") or (D/"state/train2.rc").exists():
                                write(stamp(k),dict(job=job,status="blocked",after=owner))
                                bad.add(k)
                                pending.remove(k)
                            continue
                        assert up["out"]==hashout(up["job"])
                        prior = sha(p)
                    assert source()==src
                    pending.remove(k)
                    path = LOGS/f"{k}.{time.time_ns()}.log"
                    fd = path.open("xb")
                    args = [job["method"],str(job["seed"]),str(job["lag"]),job["rule"],*job["tags"]]
                    data = dict(job=job,code=src,parent=prior,status="running",start=time.time(),log=path.name)
                    proc = sp.Popen(["nice","-n","16",sys.executable,"-Bu",str(SRC/"episode38.py"),*args],
                                    stdout=fd,stderr=sp.STDOUT,
                                    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
                    data["pid"] = proc.pid
                    write(stamp(k),data)
                    active[k] = proc,fd,data
                    print("started",k,"active",len(active),"pending",len(pending),flush=True)
                    break
        if active or pending:
            time.sleep(2. if active else 12.)
    if bad:
        raise RuntimeError("failed or blocked "+str(sorted(bad)))
    verify(g,src)


if __name__=="__main__":
    if sys.argv[1]=="plan":
        plan()
    else:
        g = read(DOC/"loops.json")
        if sys.argv[1]=="status":
            print(Counter(state(k)for k in g))
            for k in g:
                if state(k) in ("error","running","blocked"):
                    print(k,state(k),read(stamp(k)).get("log"))
        elif sys.argv[1]=="verify":
            verify(g,source())
        elif sys.argv[1]=="run":
            slots = int(sys.argv[2])
            assert 1<=slots<=4
            execute(g,slots,"--retry"in sys.argv)
        else:
            raise ValueError(sys.argv[1])
