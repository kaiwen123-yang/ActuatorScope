"""Bounded-resource DAG for tmux. Tasks terminate on actual success or error, no time cutoff."""
from collections import Counter
import argparse
import fcntl
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

from core38 import D, ROOT, DOC, SRC, SPEC, FLOW, PILOT, read, sha, write

STATE = D/"state"


def add(graph, key, argv, outputs, after=(), cpu=1, gpu=0, ram=2300, disk=16, sources=()):
    assert key not in graph and key.replace("_","").isalnum()
    graph[key] = dict(args=argv, after=list(after), out=outputs, cpu=cpu, gpu=gpu, ram=ram, disk=disk,
                      sources=sorted(set(["core38.py",argv[0],*sources])))


def data_graph():
    g = {}
    add(g,"reference",["plant38.py","check"],["results/reference.json"],cpu=2)
    # Pilot, train and validation always precede novel performance evaluation.
    for tag in (*PILOT,*FLOW):
        add(g,"draw_"+tag,["plant38.py",tag],[f"raw/{tag}.{suffix}"for suffix in
            ("json","teacher.npz","visible.npz")],["reference"],cpu=2,disk=66)
        add(g,"bank_"+tag,["prepare38.py",tag],[f"physics/{tag}.npz",f"physics/{tag}.json"],
            ["draw_"+tag],gpu=2900,ram=3300,disk=220)
    add(g,"separation",["prepare38.py","distinct"],["results/split.json"],
        ["bank_"+tag for tag in SPEC],ram=5500)
    return g


def receipt(key):
    return STATE/(key+".json")


def manifest(name):
    path = DOC/(name+".json")
    return read(path)


def test(graph):
    owned,done = set(),set()
    for key,v in graph.items():
        assert key.replace("_","").isalnum()
        assert 0<v["cpu"]<=21 and v["gpu"]<87000 and v["ram"]<105000
        for fname in v["out"]:
            assert not Path(fname).is_absolute() and ".." not in Path(fname).parts and fname not in owned
            owned.add(fname)
        assert v["out"] and v["args"][0].endswith(".py")
        for f in v["sources"]:
            assert (SRC/f).is_file() and Path(f).name==f
        for dep in v["after"]:
            if dep not in graph:
                assert receipt(dep).is_file(), dep
    while len(done)<len(graph):
        ready = [k for k,v in graph.items() if k not in done and (set(v["after"]) & graph.keys()) <= done]
        assert ready, "dependency cycle"
        done.update(ready)
    return len(owned)


def hashout(v):
    return {f:sha(D/f) for f in v["out"] if (D/f).is_file()}


def usage():
    return float(dict(x.split() for x in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())["usage_usec"])*1e-6


def available():
    m = Path("/sys/fs/cgroup")
    s = dict(line.split() for line in (m/"memory.stat").read_text().splitlines())
    ram = (int((m/"memory.max").read_text())-int(s["anon"])-int(s["shmem"]))//2**20
    free = int(sp.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                text=True).splitlines()[0])
    return ram, free, shutil.disk_usage(D).free//2**20


def status(g):
    states = {k:(read(receipt(k))["status"] if receipt(k).exists() else "pending") for k in g}
    print(dict(Counter(states.values())))
    for k,s in states.items():
        if s in ("error","running"):
            v = read(receipt(k))
            print(s,k,v.get("log",""),v.get("pid",""))
    return states


def source(job):
    return {p:sha(SRC/p) for p in job["sources"]}


def run(name,slots,retry):
    guard = (STATE/"queue.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    g = manifest(name)
    print(name, len(g), "outputs", test(g),flush=True)
    digest = sha(DOC/(name+".json"))
    done,bad,active = set(),set(),{}
    for k,v in g.items():
        for dep in v["after"]:
            if dep not in g and dep not in done:
                r = read(receipt(dep))
                assert r["status"]=="ok" and r["out"]==hashout(r["job"]), dep
                done.add(dep)
        p = receipt(k)
        if not p.exists():
            continue
        r = read(p)
        if r["status"]=="ok":
            assert r["job"]==v and source(v)==r["source"] and r["out"]==hashout(v), k
            assert r["inputs"]=={dep:sha(receipt(dep)) for dep in v["after"]}, k
            done.add(k)
        elif r["status"]=="running" and Path("/proc",str(r["pid"])).is_dir():
            raise ValueError(f"worker still active: {k}")
        elif retry:
            p.rename(p.with_suffix(".previous_"+str(time.time_ns())+".json"))
        else:
            bad.add(k)
    pending = [k for k in g if k not in done|bad]
    before = usage(),time.monotonic()
    time.sleep(.5)
    while pending or active:
        for k,(proc,log,rec) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            v = g[k]
            rec.update(end=time.time(),rc=code,out=hashout(v))
            valid = (code==0 and len(rec["out"])==len(v["out"]) and source(v)==rec["source"]
                     and digest==sha(DOC/(name+".json")))
            rec["status"] = "ok" if valid else "error"
            write(receipt(k),rec)
            (done if valid else bad).add(k)
            del active[k]
            print(k,rec["status"],round(rec["end"]-rec["start"],1),flush=True)
        if not pending and not active:
            break
        for key in pending[:]:
            v = g[key]
            failed = sorted(set(v["after"]) & bad)
            if failed:
                write(receipt(key),dict(status="blocked",job=v,upstream=failed))
                bad.add(key)
                pending.remove(key)
        if pending and len(active)<slots:
            ram,gpu,disk = available()
            now = usage(),time.monotonic()
            busy = max(0., (now[0]-before[0])/max(now[1]-before[1],.02))
            before = now
            # Leave system and neighbour headroom. Lower priority for CPU and launch serially.
            cpu = min(21-sum(g[k]["cpu"] for k in active),max(0,int(24.5-busy)))
            ram -= 11000
            gpu -= 11500
            disk -= 45000
            candidates = [k for k in pending if set(g[k]["after"])<=done]
            for key in candidates:
                v = g[key]
                # A shared cgroup may be CPU saturated with ample idle VRAM. Only GPU
                # tasks with a single low-priority host thread can use these two lanes.
                spare_lane = (v["gpu"] > 0 and v["cpu"] == 1 and len(active)<2 and
                              ram>=v["ram"]+8192 and gpu>=v["gpu"]+8192)
                if (cpu<v["cpu"] and not spare_lane) or gpu<v["gpu"] or ram<v["ram"] or disk<v["disk"]:
                    continue
                if sum(g[k]["gpu"] for k in active)+v["gpu"]>80000:
                    continue
                if sum(g[k]["ram"] for k in active)+v["ram"]>92000:
                    continue
                assert sha(DOC/(name+".json"))==digest
                pending.remove(key)
                start = time.time()
                logfile = D/"logs"/(key+"."+str(time.time_ns())+".log")
                log = logfile.open("xb")
                env = dict(os.environ,OMP_NUM_THREADS=str(v["cpu"]),MKL_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",CODEX_HOOK="0")
                rec = dict(start=start,job=v,source=source(v),graph=digest,
                           dispatcher=sha(__file__),cpu_busy=busy,low_priority_lane=bool(cpu<v["cpu"]),
                           inputs={n:sha(receipt(n)) for n in v["after"]},log=logfile.name,
                           revision=read_head(),status="running")
                proc = sp.Popen(["nice","-n","18" if busy>21. else "8",sys.executable,"-Bu",str(SRC/v["args"][0]),*v["args"][1:]],
                                cwd=ROOT,stdout=log,stderr=sp.STDOUT,env=env)
                rec.update(pid=proc.pid)
                write(receipt(key),rec)
                active[key] = proc,log,rec
                print("start",key,"active",len(active),"headroom",cpu,gpu,ram,flush=True)
                break
        if pending or active:
            time.sleep(1.2 if len(active)<slots else 2.)
    status(g)
    if bad:
        raise SystemExit(2)


def read_head():
    f = D.parent/"base"
    return f.read_text().strip() if f.is_file() else sp.check_output(["git","rev-parse","HEAD"],text=True).strip()


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("command",choices=["plan","run","status","verify"])
    a.add_argument("name")
    a.add_argument("--slots",type=int,choices=range(1,9),default=6)
    a.add_argument("--retry",action="store_true")
    v = a.parse_args()
    if v.command=="plan":
        assert v.name=="data"
        graph = data_graph()
        print(len(graph),test(graph))
        write(DOC/"data.json",graph)
    elif v.command=="run":
        run(v.name,v.slots,v.retry)
    else:
        g = manifest(v.name)
        status(g)
        if v.command=="verify":
            count = test(g)
            for k,j in g.items():
                r = read(receipt(k))
                assert r["status"]=="ok" and r["job"]==j and r["source"]==source(j)
                assert r["out"]==hashout(j) and len(j["out"])==len(r["out"])
                assert all(read(receipt(dep))["end"]<=r["start"] and r["inputs"][dep]==sha(receipt(dep))
                           for dep in j["after"])
            print("verified",len(g),count)
