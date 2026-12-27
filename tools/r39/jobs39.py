"""Finite, receipt-driven task graph. Run inside a user-owned tmux session. No expiry."""
from base39 import OUT, SRC, CODE, read, sha, signed, write
import collections
import concurrent.futures as cf
import fcntl
import os
import re
import subprocess as sp
import sys
import time


def job(key, args, outputs, deps=(), pool="cpu", sources=(), inputs=()):
    assert re.fullmatch("[A-Za-z0-9_]+",key) and pool in ("gpu","cpu")
    files = [SRC/"base39.py", SRC/"jobs39.py", SRC/args[0], *sources]
    recipe = dict(args=list(map(str,args)), outputs=[str(o.relative_to(OUT))for o in outputs],
                  deps=list(deps), pool=pool, code=signed(*files),
                  inputs={str(p.relative_to(OUT)):sha(p)for p in inputs})
    return key, recipe


def enough(pool,need):
    if pool=="cpu":
        return True
    r=sp.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(r.strip())>=need


def run(graph, items, limits, reserve=9500, check=False):
    graphfile=OUT/"state"/(graph+".graph.json")
    lock=(OUT/"state"/(graph+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    items=list(items)
    g=dict(items)
    assert len(g)==len(items)>0
    targets=[f for k,v in items for f in v["outputs"]]
    assert len(set(targets))==len(targets)
    assert all(v["outputs"] and all(u in g for u in v["deps"]) for k,v in items)
    if graphfile.exists():
        assert read(graphfile)==g, "Version changed. Use a separate graph or restore the pinned code."
    else:
        assert not check
        write(graphfile,g)
    def path(k):
        return OUT/"state"/(graph+"_"+k+".json")
    def collect(v):
        return {f:sha(OUT/f) for f in v["outputs"]}
    def receipt(k,v):
        return dict(job=k,recipe=v,parents={a:sha(path(a))for a in v["deps"]})
    def worker(k,v):
        log=OUT/"logs"/f"{graph}_{k}.{time.time_ns()}.log"
        record=receipt(k,v)
        record.update(log=log.name,start=time.time())
        try:
            assert all(sha(CODE/p)==x for p,x in v["code"].items())
            with log.open("xb") as fd:
                rc=sp.call([sys.executable,"-Bu",str(SRC/v["args"][0]),*v["args"][1:]],cwd=CODE,
                           stdout=fd,stderr=sp.STDOUT,env={**os.environ,"PYTHONUNBUFFERED":"1"})
            assert rc==0, f"exit {rc}"
            assert record["parents"]==receipt(k,v)["parents"]
            assert all(sha(CODE/p)==x for p,x in v["code"].items())
            record.update(end=time.time(),files=collect(v),log_sha=sha(log))
            write(path(k),record)
            return True
        except Exception as e:
            record.update(end=time.time(),error=str(e))
            write(log.with_suffix(".failed.json"),record)
            print("failed",k,log.name,str(e),flush=True)
            return False
    done=set()
    failed=set()
    blocked=set()
    pending=dict(g)
    live={}
    with cf.ThreadPoolExecutor(max_workers=sum(limits.values()))as ex:
        while pending or live:
            progress=False
            for k,f in list(live.items()):
                if f.done():
                    (done if f.result()else failed).add(k)
                    print(k,"done" if k in done else "failed",len(done),"/",len(g),flush=True)
                    del live[k]
                    progress=True
            for k,v in list(pending.items()):
                if any(u in failed|blocked for u in v["deps"]):
                    blocked.add(k)
                elif not set(v["deps"])<=done:
                    continue
                elif path(k).exists():
                    r=read(path(k))
                    assert all(r[x]==v0 for x,v0 in receipt(k,v).items()),k
                    assert collect(v)==r["files"] and sha(OUT/"logs"/r["log"])==r["log_sha"],k
                    assert all(read(path(u))["end"]<=r["start"]for u in v["deps"])
                    done.add(k)
                else:
                    assert not check, k
                    count=sum(g[x]["pool"]==v["pool"]for x in live)
                    if count>=limits[v["pool"]] or not enough(v["pool"],reserve):
                        continue
                    live[k]=ex.submit(worker,k,v)
                    print("started",k,flush=True)
                pending.pop(k)
                progress=True
            if not progress:
                assert live or any(set(v["deps"])<=done for v in pending.values()),"Dependency cycle"
                if live:
                    cf.wait(list(live.values()),timeout=4.,return_when=cf.FIRST_COMPLETED)
                else:
                    time.sleep(8.)
    stats=dict(graph=graph,sha=sha(graphfile),success=len(done),failed=sorted(failed),
        blocked=sorted(blocked),edges=sum(len(v["deps"])for v in g.values()),
        files=sum(len(g[k]["outputs"])for k in done),bytes=sum((OUT/f).stat().st_size for k in done for f in g[k]["outputs"]),
        tickets={k:sha(path(k))for k in sorted(done)})
    if not check:
        write(OUT/"state"/(graph+".report.json"),stats)
    else:
        assert read(OUT/"state"/(graph+".report.json"))==stats
    print({k:v for k,v in stats.items()if k!="tickets"},flush=True)
    assert not failed and not blocked and len(done)==len(g)
