"""MX batch coordinator and read-only verifier. It never publishes or deletes data.

Run inside tmux via mx_suite.sh. No per-stage wall time or whole-batch timer.
For a new run, use a fresh authorized RUN (including the required calibration files).
On a partial RUN, retain completed work and refuse to relaunch failed/ambiguous jobs.
"""
import argparse
import csv
import fcntl
import json
import os
import subprocess as sp
import sys
import traceback
import time
from pathlib import Path

from mx_flow import DIR,SRC,TOP,summary,verify_graph,verify,digest,now,write

# name, required prior graphs, CPU budget, GPU process budget.
PLAN=[
 ("gate",(),6,0),
 ("field",(),4,2),
 ("ident",(),7,0),
 ("touch",(),5,0),
 ("contactid",(),6,0),
 ("pilot",("gate",),6,0),
 ("wave",("pilot",),13,0),
 ("exact",("wave",),6,0),
 ("encoder",("ident",),3,2),
 ("drive",("encoder",),9,0),
 ("calibrate",("touch",),3,2),
 ("touchpolicy",("calibrate",),10,0),
 ("offset",("contactid",),11,2),
 ("joint",("offset",),10,1),
 ("stream",("joint",),1,0),
 ("folds",("wave",),8,0),
 ("separate",("wave",),7,0),
 ("learn",("folds",),4,3),
 ("test",("learn",),3,2),
 ("cross",("learn",),9,2),
 ("branches",("cross",),11,0),
 ("space",("cross",),10,0),
 ("finetune",("learn","branches"),4,3),
 ("dualcheck",("finetune",),10,2),
 ("descent",("finetune",),11,2),
 ("interval",("descent",),7,0),
 ("inverse",("encoder","descent"),14,1),
 ("longid",("inverse",),14,0),
 ("transfer",("encoder",),13,1),
 ("return",("transfer",),14,0),
 ("horizon",("return",),14,0),
 ("reject",("horizon",),14,1),
]

def dependency_check(plan):
    seen=set()
    for name,edges,cpus,gpus in plan:
        assert name not in seen and not set(edges)-seen
        assert 0<=gpus<=4 and 1<=cpus<=25
        assert (SRC/f"mx_{name}.py").is_file(),name
        seen.add(name)
    return seen

def profile():
    # The failed original summary is excluded; only its 44 signed upstream jobs plus the corrected summary count.
    recovered=(DIR/"feedback"/"manifest.json").exists()
    plan=PLAN.copy()
    if recovered:
        if (DIR/"dualcheck"/"manifest.json").exists():
            raise RuntimeError("two feedback graph histories; keep scopes separate")
        plan=[("recheck",edge,1,0) if name=="dualcheck" else (name,edge,c,g)for name,edge,c,g in plan]
    dependency_check(plan)
    return plan,recovered

def checksum(path):
    data=json.loads(path.read_text())
    return {k:data[k] for k in ("start","started","ended","exit","attempt","files","deps") if k in data}

def active(name):
    return sp.run(["tmux","has-session","-t","=as39-mx-"+name],capture_output=True).returncode==0

def wrappers(name):
    stats=[]
    for p in DIR.glob(name+".wrapper.*.exit"):
        try:stats.append((p.stat().st_mtime_ns,int(p.read_text())))
        except (OSError,ValueError):continue
    return [x for _,x in sorted(stats)]

def validate(name):
    verify_graph(name,True)
    root=DIR/name
    manifest=json.loads((root/"manifest.json").read_text())
    keys=list(manifest["spec"])
    state=summary(root)
    assert state["done"]==state["total"]==len(keys)
    assert not (state["running"] or state["waiting"] or state["failed"] or state["blocked"])
    if name=="recheck":
        from mx_rescore import recover
        recovered=recover()
        assert len(recovered)==44
    return True

def facts(name,keys=None):
    root=DIR/name
    mf=root/"manifest.json"
    if keys is None:keys=list(json.loads(mf.read_text())["spec"])
    files=0;size=0;starts=[];ends=[]
    chain=__import__("hashlib").sha256()
    for key in sorted(keys):
        p=root/key/"done.json";r=checksum(p)
        assert r["exit"]==0
        assert checksum(root/key/r["attempt"]/"exit.json")==r
        entries=r["files"]
        files+=len(entries);size+=sum(v[0]for v in entries.values())
        starts.append(r["started"]);ends.append(r["ended"])
        chain.update((key+" "+digest(p)+"\n").encode())
        for parent,stamp in r["deps"].items():
            path=root/parent/"done.json"
            assert digest(path)==stamp
            assert checksum(path)["ended"]<=r["started"]
    return dict(graph=name,successful=len(keys),files=files,bytes=size,
                first=min(starts),last=max(ends),receipt_digest=chain.hexdigest())

def audit(out=None):
    plan,recovered=profile()
    results=[]
    for name,edges,c,g in plan:
        validate(name)
        # A successful graph whose wrapper was interrupted is not a successful wrapper.
        codes=wrappers(name)
        assert codes and codes[-1]==0,(name,codes)
        if name=="recheck":
            from mx_rescore import recover
            results.append(facts("feedback",recover().keys()))
        results.append(facts(name))
    header=dict(graphs=len(plan),entries=len(results),checks=sum(r["successful"] for r in results),
                files=sum(r["files"]for r in results),bytes=sum(r["bytes"]for r in results),
                old_feedback_recovered=recovered,stamp=now())
    print("VERIFIED",json.dumps(header),flush=True)
    if out:
        out.mkdir(exist_ok=False,parents=True)
        with (out/"mx_receipts.csv").open("w",newline="")as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
            w.writeheader();w.writerows(results)
        write(out/"mx_rollup.json",header)
    return header

def group_ready(plan,current,running,ready,failed,cpu,gpu):
    use={n:(c,g) for n,_,c,g in plan}
    left=cpu-sum(use[k][0] for k in running)
    cards=gpu-sum(use[k][1] for k in running)
    new=[];block=[]
    for n,req,c,g in plan:
        if n not in current:continue
        if set(req)&failed:block.append(n)
        elif set(req)<=ready and c<=left and g<=cards:
            new.append(n);left-=c;cards-=g
    return new,block

def watch(plan):
    for n,_,_,_ in plan:
        state=summary(DIR/n)
        print(n,state["state"],state.get("done",0),"/",state.get("total",0),
              "running",len(state.get("running",{})),"failed",state.get("failed",[]),
              "wrapper exits",wrappers(n))

def run(cpu,gpu):
    plan,recovered=profile()
    assert max(p[2]for p in plan)<=cpu<=25 and max(p[3]for p in plan)<=gpu<=4
    DIR.mkdir(exist_ok=True,parents=True)
    with (DIR/"coordinator.lock").open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch(plan,recovered,cpu,gpu)

def dispatch(plan,recovered,cpu,gpu):
    current=set(n for n,_,_,_ in plan)
    running={};ready=set();failures={};paths={}
    def publish():
        write(DIR/"coordinator.json",dict(stamp=now(),ready=sorted(ready),pending=sorted(current),
              live=sorted(running),failures=failures,cpu=cpu,gpu_processes=gpu))
    def check(n):
        try:
            validate(n)
            codes=wrappers(n)
            assert codes and codes[-1]==0,(n,codes)
            ready.add(n)
        except Exception:
            failures[n]=traceback.format_exc()[-800:]
    # An already running stage is attached logically, not restarted.
    for n,_,c,g in plan:
        path=DIR/n
        if active(n):
            running[n]=None;current.remove(n)
        elif summary(path)["state"]=="complete":
            check(n);current.remove(n)
        elif path.exists() or wrappers(n):
            failures[n]="interrupted or failed graph; inspect prior attempts";current.remove(n)
    if recovered and "recheck" in current:
        failures["recheck"]="original failed feedback needs deliberate recovery";current.remove("recheck")
    while current or running:
        for name in list(running):
            if active(name):continue
            if name in paths and not Path(paths[name]+".exit").exists():
                failures[name]="wrapper gone without exit receipt"
            else:check(name)
            del running[name]
        new,blocked=group_ready(plan,current,running,ready,set(failures),cpu,gpu)
        for n in blocked:
            failures[n]="upstream failure";current.remove(n)
        for name in new:
            _,_,c,g=next(x for x in plan if x[0]==name)
            current.remove(name)
            try:
                text=sp.check_output(["bash",str(SRC/"mx_tmux.sh"),name,"--workers",str(c),"--gpus",str(g)],
                                     text=True,cwd=TOP)
                session,wrapper=text.strip().splitlines()[-1].split(" ",1)
                assert session=="as39-mx-"+name
                paths[name]=wrapper;running[name]=None
                print(now(),"launched",name,flush=True)
            except Exception:
                failures[name]=traceback.format_exc()[-800:]
        publish()
        if not new and not blocked and current and not running:
            raise RuntimeError("unresolved dependencies or resource budget")
        if running:time.sleep(3.)
    publish()
    if failures:raise RuntimeError("failed/blocked graphs: "+",".join(sorted(failures)))
    audit()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("status","run","verify","plan"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--workers",type=int,default=23)
    parser.add_argument("--gpus",type=int,default=4)
    args=parser.parse_args()
    if args.mode=="status":watch(profile()[0])
    elif args.mode=="verify":audit(args.out)
    elif args.mode=="plan":print(*profile()[0],sep="\n")
    else:run(args.workers,args.gpus)
