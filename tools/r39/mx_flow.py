"""Completion-driven execution for MX offline studies; no wall-clock job cutoff.

Under tmux run 'python -Bu tools/r39/mx_flow.py run <graph> --workers N'.
Stage files expose plan(), returning a dict of job name -> Task. Scripts write
inside MX_OUT and read dependencies through dep(). Summaries use result.json.
"""
import argparse
import dataclasses
import datetime
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
from zoneinfo import ZoneInfo

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[1]
DIR=Path(os.environ["RUN"]).resolve()/"r39"/"abcnext"
assert __debug__ and not os.environ.get("PYTHONOPTIMIZE")

def now():
    return datetime.datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()

def write(path,data):
    tmp=path.with_suffix(".tmp"+str(os.getpid()))
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,sort_keys=True)+"\n")
    tmp.replace(path)

def result(data):
    write(Path(os.environ["MX_OUT"])/"result.json",data)

def dep(job):
    return Path(json.loads(os.environ["MX_DEPS"])[job])

def validate_name(s):
    if not re.fullmatch("[a-zA-Z0-9_-]+",s):raise ValueError(s)
    return s

@dataclasses.dataclass
class Task:
    script:str
    args:tuple=()
    deps:tuple=()
    files:tuple=()
    cpu:int=1
    gpu:int=0

def describe(plan,graph):
    common=[SRC/"mx_flow.py",SRC/("mx_"+graph+".py")]
    paths=sorted(set(common+[SRC/job.script for job in plan.values()]+
                     [SRC/p for job in plan.values() for p in job.files]))
    # Input keys are run-independent identifiers. Only the controlled manifest stores paths.
    code={str(f.resolve()):digest(f) for f in paths}
    spec={name:dataclasses.asdict(job) for name,job in plan.items()}
    for name,job in plan.items():
        validate_name(name)
        if any(k not in plan for k in job.deps):raise ValueError(name)
        assert job.cpu>=1 and job.gpu>=0
    todo=set(plan)
    while todo:
        ready={k for k in todo if todo.isdisjoint(plan[k].deps)}
        if not ready:raise ValueError("cycle")
        todo-=ready
    return dict(inputs=code,spec=json.loads(json.dumps(spec,default=str)))

def scan(folder):
    return {str(x.relative_to(folder)):[x.stat().st_size,digest(x)] for x in sorted(folder.rglob("*"))
            if x.is_file() and not x.is_symlink()}

def verify(taskpath,full=True):
    receipt=json.loads((taskpath/"done.json").read_text())
    assert receipt["exit"]==0 and receipt["files"]
    p=taskpath/receipt["attempt"]/"out"
    if full:
        if scan(p)!=receipt["files"]:raise ValueError("receipt mismatch "+str(taskpath))
    else:assert (p/"result.json").is_file()
    return p

def statcpu():
    v=int(Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines()[0].split()[1])
    return v,time.monotonic()

def memory_margin():
    stat=dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
    return (int(Path("/sys/fs/cgroup/memory.max").read_text())-int(stat["anon"])-int(stat["shmem"]))//2**20

def free_gpu():
    s=sp.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(s.splitlines()[0])

def start(base,name,job,done):
    folder=base/name
    folder.mkdir(exist_ok=True)
    attempt=folder/("run%03d"%(len(list(folder.glob("run*")))+1))
    attempt.mkdir()
    (attempt/"out").mkdir()
    ed={k:str(done[k]) for k in job.deps}
    env=dict(os.environ,MX_DEPS=json.dumps(ed),MX_OUT=str(attempt/"out"),MX_GRAPH=str(base),
             MX_JOB=name,OMP_NUM_THREADS=str(job.cpu),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    if not job.gpu: env["CUDA_VISIBLE_DEVICES"]=""
    cmd=[sys.executable,"-Bu",str(SRC/job.script),*map(str,job.args)]
    stamp=now()
    with (attempt/"log").open("w") as fp:
        proc=sp.Popen(cmd,stdout=fp,stderr=sp.STDOUT,env=env,cwd=TOP)
    info=dict(started=stamp,attempt=attempt.name,command=cmd,pid=proc.pid,
              deps={k:digest(base/k/"done.json") for k in job.deps})
    write(attempt/"start.json",info)
    return proc,attempt,info

def summary(base):
    path=base/"state.json"
    if not path.exists():return {"state":"absent"}
    return json.loads(path.read_text())

def run(graph,workers,gpus,resume):
    plan=importlib.import_module("mx_"+graph).plan()
    base=DIR/graph
    base.mkdir(parents=True,exist_ok=True)
    lock=(base/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
    desc=describe(plan,graph)
    manifest=base/"manifest.json"
    if manifest.exists():
        assert resume,"run already exists; verify or use --resume"
        assert desc==json.loads(manifest.read_text()),"source changed; register a separate graph"
        for pid in summary(base).get("running",{}).values():
            if Path("/proc",str(pid)).exists():raise RuntimeError(("possible active process",pid))
    else: write(manifest,desc)
    assert max(j.cpu for j in plan.values())<=workers
    assert gpus or not any(j.gpu for j in plan.values())
    done={k:verify(base/k) for k in plan if (base/k/"done.json").exists()}
    pending=set(plan)-done.keys()
    running={};failed=set();blocked=set()
    last=statcpu()
    def update(status):
        write(base/"state.json",dict(state=status,stamp=now(),total=len(plan),done=len(done),
              failed=sorted(failed),blocked=sorted(blocked),waiting=len(pending),
              running={k:x[0].pid for k,x in running.items()}))
    update("active")
    while pending or running:
        for name,(proc,attempt,info) in list(running.items()):
            rc=proc.poll()
            if rc is None:continue
            del running[name]
            info.update(ended=now(),exit=rc)
            if rc==0:
                try:
                    data=json.loads((attempt/"out/result.json").read_text())
                    if not isinstance(data,(dict,list)) or not data:raise ValueError("empty output")
                    info.update(files=scan(attempt/"out"))
                    if not info["files"]:raise ValueError("no files")
                except Exception as exc:
                    rc=-999;info.update(exit=rc,error=repr(exc))
            write(attempt/"exit.json",info)
            print(info["ended"],name,"exit",rc,flush=True)
            if rc: failed.add(name)
            else:
                write(base/name/"done.json",info)
                done[name]=attempt/"out"
        used=sum(plan[k].cpu for k in running)
        used_gpu=[plan[k].gpu for k in running if plan[k].gpu]
        cur=statcpu()
        load=(cur[0]-last[0])*1e-6/max(.001,cur[1]-last[1]);last=cur
        # Respect other projects when the shared 25-core cgroup is busy.
        add=max(1,min(workers,round(24.5-load))) if running else min(workers,5)
        free=None
        for k,job in plan.items():
            if k not in pending:continue
            if (failed|blocked).intersection(job.deps):
                pending.remove(k);blocked.add(k);continue
            if not all(j in done for j in job.deps):continue
            if used+job.cpu>workers or (add<job.cpu and running):continue
            if memory_margin()<4096:continue
            if job.gpu:
                if len(used_gpu)>=gpus:continue
                if free is None:free=free_gpu()
                if free<job.gpu+4096:continue
                free-=job.gpu;used_gpu.append(job.gpu)
            if any(digest(Path(f))!=h for f,h in desc["inputs"].items()):
                raise RuntimeError("source changed during graph")
            running[k]=start(base,k,job,done)
            print(now(),"start",k,flush=True)
            pending.remove(k);used+=job.cpu;add-=job.cpu
        update("active")
        if pending or running:time.sleep(1.)
    update("failed" if failed or blocked else "complete")
    if failed or blocked:raise SystemExit(1)
    verify_graph(graph,True)

def verify_graph(graph,full):
    base=DIR/graph
    manifest=json.loads((base/"manifest.json").read_text())
    assert summary(base)["state"]=="complete"
    for f,h in manifest["inputs"].items():assert digest(Path(f))==h,f
    total=0
    for name,job in manifest["spec"].items():
        verify(base/name,full)
        info=json.loads((base/name/"done.json").read_text())
        assert info["deps"]=={k:digest(base/k/"done.json") for k in job["deps"]}
        total+=sum(v[0] for v in info["files"].values())
    print("verified",graph,len(manifest["spec"]),total,"bytes",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["run","status","verify"])
    ap.add_argument("graph",type=validate_name)
    ap.add_argument("--workers",type=int,default=8,choices=range(1,26))
    ap.add_argument("--gpus",type=int,default=1,choices=range(5))
    ap.add_argument("--resume",action="store_true")
    args=ap.parse_args()
    if args.mode=="run":run(args.graph,args.workers,args.gpus,args.resume)
    elif args.mode=="verify":verify_graph(args.graph,True)
    else:print(json.dumps(summary(DIR/args.graph)))
