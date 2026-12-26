"""Independent dependency-aware runner for the joint policy tests. No experiment time limit."""
import fcntl
from collections import Counter
from pathlib import Path
import sys,os,time
import subprocess as sp
from core38 import D,SRC,sha,read,write
from latent_loops38 import ROOT,PLAN,design,paths,version,check,POLICY
from queue38 import available,receipt,hashout,usage

FLAGS=ROOT/"status"
FLAGS.mkdir(exist_ok=True)


def flag(k):
    return FLAGS/(k+".json")


def inspect(k,v):
    stamp=version(v)
    items={}
    for tag in POLICY:
        for lag,menu,layer in v["variants"]:
            f,g,meta=paths(k,tag,lag,menu,layer)
            items[meta.stem]=check(f,g,meta,stamp)
    assert len(items)==len(v["variants"])*len(POLICY)
    return items


def ready(job):
    p=receipt(job["after"])
    if not p.is_file():
        return "pending"
    return read(p)["status"]


def status(g):
    out=Counter()
    for k in g:
        r=read(flag(k)) if flag(k).exists() else {"status":"pending"}
        out[r["status"]]+=1
        if r["status"] in ("running","error","blocked"):
            print(k,r["status"],r.get("log",""))
    print(dict(out),flush=True)


def verify(g):
    seen={}
    for k,v in g.items():
        rec=read(flag(k))
        assert rec["status"]=="ok" and rec["version"]==version(v)
        assert rec["dependency"]==sha(receipt(v["after"]))
        assert rec["items"]==inspect(k,v)
        seen[k]=sha(flag(k))
    assert len(seen)==46
    write(ROOT/"verified.json",dict(groups=len(seen),policies=396,cases=2376,arms=2376*1024,
            sources=seen,graph=sha(PLAN)))
    print("verified",len(seen),2376,2376*1024,flush=True)


def run(g,retry):
    lock=(FLAGS/"control.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest=sha(PLAN)
    failed=set()
    active={}
    # Prioritize same-budget comparisons with varied per-job costs.
    pending=sorted(g,key=lambda k:(g[k]["seed"]%10,g[k]["name"] not in
               ("belief","point","neural","history","joint","gru"),g[k]["name"]))
    for k,v in g.items():
        if not flag(k).exists():
            continue
        rec=read(flag(k))
        if rec["status"]=="ok":
            assert rec["items"]==inspect(k,v) and rec["dependency"]==sha(receipt(v["after"]))
            pending.remove(k)
        elif rec["status"]=="running" and Path("/proc",str(rec["pid"])).exists():
            raise RuntimeError("active worker "+k)
        elif retry:
            flag(k).rename(FLAGS/(k+"_earlier_"+str(time.time_ns())+".json"))
        else:
            pending.remove(k)
            failed.add(k)
    previous=usage(),time.monotonic()
    while pending or active:
        for k,(proc,record,fd) in list(active.items()):
            rc=proc.poll()
            if rc is None:
                continue
            fd.close()
            record.update(rc=rc,end=time.time(),status="error" if rc else "ok")
            if not rc:
                try:
                    assert digest==sha(PLAN) and version(g[k])==record["version"]
                    record["items"]=inspect(k,g[k])
                except Exception as e:
                    record.update(status="error",verification=type(e).__name__)
            if record["status"]=="error":
                failed.add(k)
            write(flag(k),record)
            del active[k]
            print(k,record["status"],round(record["end"]-record["start"],1),flush=True)
        for k in pending[:]:
            dep=ready(g[k])
            if dep in ("blocked","error") or (dep!="ok" and (D/"state/latenttrain.rc").exists()):
                pending.remove(k)
                failed.add(k)
                write(flag(k),{"status":"blocked","after":g[k]["after"]})
        if not pending and not active:
            break
        if pending:
            ram,gpu,disk=available()
            now=usage(),time.monotonic()
            busy=(now[0]-previous[0])/max(.25,now[1]-previous[1])
            previous=now
            training=not (D/"state/latenttrain.rc").exists()
            forecasting=not (D/"state/latentforecast.rc").exists()
            limit=1 if training else (2 if forecasting else 4)
            if busy>20.:
                limit=1
            if len(active)<limit and ram>20000 and gpu>(20800 if training else 19100) and disk>55000:
                for k in pending:
                    if ready(g[k])!="ok":
                        continue
                    b=g[k]
                    source=receipt(b["after"])
                    parent=read(source)
                    assert parent["out"]==hashout(parent["job"]) and sha(PLAN)==digest
                    log="nctrl_"+k+"."+str(time.time_ns())+".log"
                    fd=(D/"logs"/log).open("xb")
                    env=dict(os.environ,OMP_NUM_THREADS="1" if busy>=19 else "2",
                             MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CODEX_HOOK="0")
                    stamp=version(b)
                    proc=sp.Popen(["nice","-n","17",sys.executable,"-Bu",str(SRC/"latent_loops38.py"),k],
                                  stdout=fd,stderr=sp.STDOUT,env=env)
                    rec=dict(pid=proc.pid,log=log,start=time.time(),version=stamp,dependency=sha(source),
                             status="running",cpu_usage=busy,free_gpu_mib=gpu)
                    active[k]=proc,rec,fd
                    write(flag(k),rec)
                    pending.remove(k)
                    print("started",k,"remaining",len(pending),"active",len(active),"free",gpu,flush=True)
                    break
        time.sleep(5 if not active else 3)
    status(g)
    if failed:
        raise RuntimeError(sorted(failed))
    verify(g)


if __name__=="__main__":
    jobs=read(PLAN)
    assert design()==jobs
    if sys.argv[1]=="run":
        run(jobs,"--retry" in sys.argv)
    elif sys.argv[1]=="verify":
        verify(jobs)
    elif sys.argv[1]=="status":
        status(jobs)
    else:
        raise ValueError(sys.argv[1])
