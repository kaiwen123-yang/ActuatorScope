"""M queue with its own receipt directory. Respect shared hardware and verify every upstream output."""
from pathlib import Path
import sys
import subprocess as sp
from core38 import D,DOC,SRC,sha,read,write
from after38 import wait_stage
import queue38 as base

ROOT=D/"memory"
STATE=ROOT/"state"
STATE.mkdir(exist_ok=True,parents=True)
base.STATE=STATE
SOURCES=("memory_observer38.py","memory_physics38.py","memory_check38.py","memory_interface38.py",
         "program_mechanics38.py","program_observer38.py","program_train38.py","program_data38.py",
         "program_check38.py","latent38.cu","latent_observer38.py","latent_train38.py","memory_queue38.py")


def graph():
    import memory_train38 as train
    g={}
    base.add(g,"mm_numerical",["memory_check38.py"],["memory/results/history_check.json"],
             gpu=4300,ram=3900,sources=SOURCES)
    base.add(g,"mm_interfaces",["memory_interface38.py"],["memory/results/interface.json"],["mm_numerical"],
             gpu=5300,ram=4800,sources=SOURCES)
    for m in train.METHODS:
        base.add(g,"mm_pilot_"+m,["memory_train38.py","pilot",m],
             ["memory/results/pilot_"+m+".json"],["mm_interfaces"],gpu=6800,ram=5100,sources=SOURCES)
    for m,s in train.FIT:
        label=f"{m}_{s}"
        base.add(g,"mm_train_"+label,["memory_train38.py",m,str(s)],
             [f"memory/models/{label}.{suffix}"for suffix in ("pt","resume","json")],
             ["mm_pilot_"+k for k in train.METHODS],gpu=13200,ram=5500,disk=60,sources=SOURCES)
    print(len(g),base.test(g),flush=True)
    write(DOC/"memory_training.json",g)


def verify(name):
    g=base.manifest(name)
    count=base.test(g)
    for k,job in g.items():
        r=read(base.receipt(k))
        assert r["status"]=="ok" and r["job"]==job and r["source"]==base.source(job),k
        assert r["out"]==base.hashout(job) and len(r["out"])==len(job["out"]),k
        assert r["graph"]==sha(DOC/(name+".json")) and r["dispatcher"]==sha(base.__file__)
        assert all(read(base.receipt(dep))["end"]<=r["start"]and
                   sha(base.receipt(dep))==r["inputs"][dep]for dep in job["after"]),k
    print("verified",name,len(g),count,flush=True)


def prerequisite():
    # Only drive, nodiff, neural are initializers. Other U models may still be training.
    import memory_train38 as train
    for method,seed in train.FIT:
        train.recipe(method,seed)


def run(name,slots=6,retry=False):
    assert name.startswith("memory_") and 1<=slots<=6
    base.run(name,slots,retry)
    verify(name)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="graph":
        graph()
    elif op=="status":
        base.status(base.manifest(sys.argv[2]))
    elif op=="verify":
        verify(sys.argv[2])
    elif op=="after":
        wait_stage(sys.argv[2])
        verify(sys.argv[3])
        for stage in sys.argv[4:]:
            run(stage)
    elif op in ("run","retry"):
        if sys.argv[2]=="memory_training":
            prerequisite()
        run(sys.argv[2],int(sys.argv[3])if len(sys.argv)>3 else 6,op=="retry")
    else:
        raise ValueError(op)
