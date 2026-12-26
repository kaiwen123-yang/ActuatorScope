"""Run and verify the 10+7 study from the preregistered weights and paired controls."""
import os
import sys
from pathlib import Path
import time
import fcntl
import subprocess as sp
from collections import Counter

import numpy as np
from scipy.stats import t

from core38 import D, DOC, SRC, SEEDS, SPEC, sha, read, write, load
from queue38 import available, receipt, hashout
from direction38 import ROOT, TAGS, MODELS, KINDS, sim, sign
from loop_report38 import METRICS, pairtest
from model38 import METHODS

PLAN = DOC/"directions.json"


def design():
    result = {}
    for name,seeds in MODELS.items():
        for seed in seeds:
            dep = None if name=="hot" else f"train_{seed}_{METHODS.index(name)}_{name}"
            for rule in (("fixed","contrast")if name=="unpaired" else KINDS):
                key = f"{name}_{seed}_{rule}"
                result[key]=dict(method=name,seed=seed,rule=rule,owner=dep)
    assert len(result)==41
    return result


def flag(k):
    return ROOT/(k+".json")


def check_case(key):
    result = {}
    for tag in TAGS:
        f = ROOT/f"{key}_{tag}.npz"
        p = f.with_suffix(".json")
        s = read(p)
        assert s["version"]["code"]==sign() and s["version"]["data"]==sha(ROOT/"data.json")
        assert s["trajectory"]==sha(f.with_suffix(".trajectory.npz")) and s["sha"]==sha(f)
        result[tag] = sha(p)
    return result


def execute(retry):
    lock = (ROOT/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs = read(PLAN)
    assert jobs==design()
    pending = list(jobs)
    failures = []
    for k in pending.copy():
        if not flag(k).exists():
            continue
        r = read(flag(k))
        if r["status"]=="ok":
            assert r["files"]==check_case(k)
            pending.remove(k)
        else:
            if r["status"]=="running" and Path("/proc",str(r["pid"])).exists():
                raise RuntimeError(k+" active")
            if not retry:
                failures.append(k)
                pending.remove(k)
            else:
                flag(k).rename(ROOT/(k+".prior"+str(time.time_ns())+".json"))
    while pending:
        available_keys = []
        for k in pending.copy():
            j = jobs[k]
            parent = j["owner"]
            if parent:
                f = receipt(parent)
                v = read(f) if f.is_file() else {}
                if v.get("status")!="ok":
                    if v.get("status") in ("error","blocked") or (D/"state/train2.rc").exists():
                        write(flag(k),dict(status="blocked",job=j))
                        failures.append(k)
                        pending.remove(k)
                    continue
            available_keys.append(k)
        if not pending:
            break
        ram,gpu,space = available()
        if not available_keys or min(ram,gpu)<13000 or space<40000:
            time.sleep(10)
            continue
        k = available_keys[0]
        j = jobs[k]
        parent = j["owner"]
        if parent:
            v = read(receipt(parent))
            assert v["out"]==hashout(v["job"])
        print(k,"left",len(pending),flush=True)
        start = time.time()
        p = ROOT/f"{k}.{time.time_ns()}.log"
        with p.open("xb") as fd:
            proc = sp.Popen(["nice","-n","17",sys.executable,"-Bu",str(SRC/"direction38.py"),
                   j["method"],str(j["seed"]),j["rule"]],stdout=fd,stderr=sp.STDOUT)
            r = dict(status="running",job=j,pid=proc.pid,start=start,log=p.name,
                     parent=sha(receipt(parent))if parent else "",graph=sha(PLAN))
            write(flag(k),r)
            rc = proc.wait()
        r.update(end=time.time(),rc=rc,status="error" if rc else "ok")
        if rc:
            failures.append(k)
        else:
            r.update(files=check_case(k))
        write(flag(k),r)
        pending.remove(k)
    if failures:
        raise RuntimeError(failures)
    report()


def get(name,seed,rule,tag):
    key = name+"_"+str(seed)+"_"+rule
    f = ROOT/(key+"_"+tag+".npz")
    y = load(f)
    d = y["total"]
    bad = (d[:,1:]>sim.EPS).any(1)
    gain = d[:,0]
    changed = y["fork"]>=0
    pair = sim.pair
    anyarm = lambda x:x.reshape(-1,2).any(1).astype(float)
    m = dict(gain_mrad=pair(gain),eligible_mrad=pair(np.where(bad,0.,gain)),violate=anyarm(bad),
             harm=anyarm(gain< -sim.EPS),trigger=anyarm(changed),active=pair(changed.astype(float)),
             conditional_num=pair((bad&changed).astype(float)))
    raw = load(f.with_suffix(".trajectory.npz"),"decision","query_seconds")
    m["second_batch"] = pair((raw["decision"][...,0]>=10).mean(1))
    for i,col in enumerate(sim.COST_NAMES[1:]):
        m[col] = pair(d[:,i+1])
    return m,raw["query_seconds"],y["total"]


def report():
    jobs = read(PLAN)
    assert jobs==design()
    for k,j in jobs.items():
        r = read(flag(k))
        assert r["status"]=="ok" and r["graph"]==sha(PLAN) and r["files"]==check_case(k)
        if j["owner"]:
            assert r["parent"]==sha(receipt(j["owner"]))
    rows,tests,interaction = [],[],[]
    max_gap = 0.
    for tag in TAGS:
        group = {}
        for m,seeds in MODELS.items():
            records = {}
            for rule in (("fixed","contrast")if m=="unpaired" else KINDS):
                trials = [get(m,s,rule,tag)for s in seeds]
                values = {k:np.stack([x[0][k] for x in trials])for k in trials[0][0]}
                group[m,rule] = values
                scores = {k:v.mean()for k,v in values.items()}
                records[rule] = np.stack([x[2]for x in trials])
                y = values["gain_mrad"].mean(0)
                rows.append(dict(group=tag,method=m,policy=rule,parents=len(y),seeds=len(seeds),**scores,
                      conditional=scores["conditional_num"]/scores["active"] if scores["active"] else "",
                      tail_mrad=np.sort(y)[:int(np.ceil(.05*len(y)))].mean(),worst_mrad=y.min(),
                      query_batch_s=np.mean([x[1]for x in trials])))
            if m=="gru":
                max_gap = max(max_gap,float(abs(records["contrast"]-records["mean_dir"]).max()))
        for method in KINDS[:-1]:
            for k in METRICS:
                positive = -1. if k in ("violate","harm") else 1.
                d = group["joint","contrast"][k]-group["joint",method][k]
                pairtest(tests,tag,"joint",method,4,"contrast",k,positive*d,100)
        for model in ("gru","hot","unpaired"):
            for k in ("gain_mrad","eligible_mrad","violate"):
                d = lambda n:group[n,"contrast"][k]-group[n,"fixed"][k]
                value = (d("joint")-d(model))*(-1 if k=="violate" else 1)
                pairtest(interaction,tag,"joint",model,4,"contrast_minus_fixed",k,value,45)
    assert len(tests)==100 and len(interaction)==45
    sim.export(ROOT/"directions.csv",rows)
    sim.export(ROOT/"directions_primary.csv",tests)
    sim.export(ROOT/"directions_interaction.csv",interaction)
    write(ROOT/"verified.json",dict(jobs=len(jobs),groups=len(TAGS),gru_zero_gap=max_gap,
          executions=len(jobs)*len(TAGS)*512,primary=len(tests),interaction=len(interaction),code=sign()))
    print("finished",len(jobs),len(rows),len(tests),len(interaction),max_gap,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="plan":
        write(PLAN,design())
    elif sys.argv[1]=="report":
        report()
    elif sys.argv[1]=="run":
        execute("--retry"in sys.argv)
    elif sys.argv[1]=="status":
        print(Counter(read(flag(k))["status"] if flag(k).exists() else "pending" for k in design()))
