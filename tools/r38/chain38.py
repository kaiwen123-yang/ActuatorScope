"""Chain a finite set of previously registered DAGs through the actual upstream worker exit."""
import argparse
import fcntl
import subprocess as sp
import sys

from core38 import D, P1, DOC, SRC, read
from core38 import write
from queue38 import add, test


def forecast_graph():
    from predict38 import PAIRS
    from model38 import METHODS
    train = read(DOC/"training.json")
    g = {}
    pre = ("model38.py","predict38.py")
    add(g,"forecast_pilot",["predict38.py","check"],["results/forecast_check.json"],
        ["separation"],gpu=7000,ram=4200,sources=pre)
    keys = []
    for method,seed in PAIRS:
        token = f"{method}_{seed}"
        deps = ["forecast_pilot"]
        if method in METHODS:
            k = f"train_{seed}_{METHODS.index(method)}_{method}"
            assert train[k]["out"][0]==f"models/{token}.pt"
            deps.append(k)
        key = "predict_"+token
        add(g,key,["predict38.py",method,str(seed)],
            [f"pred/{token}_{tag}.npz"for tag in P1]+[f"pred/{token}.json"],
            deps,gpu=7800,ram=3900,disk=125,sources=pre)
        keys.append(key)
    add(g,"seal",["score38.py","freeze"],["pred/locked.json"],keys,sources=pre)
    for tag in P1:
        add(g,"law_"+tag,["score38.py","policy",tag],
            [f"results/actual_{tag}.npz",f"results/actual_{tag}.json"],["seal"],
            cpu=2,ram=3800,disk=55,sources=(*pre,"plant38.py"))
    out = ["results/prediction"+s+".csv"for s in ("","_primary","_zero","_more","_seeds")]
    add(g,"score_predictions",["score38.py","score"],out,["law_"+tag for tag in P1],ram=4200,sources=pre)
    print("graph",len(g),test({**train,**g}))
    write(DOC/"forecast.json",g)


def check_unlocked():
    lock = (D/"state/queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    return lock


def call(action,name,slots):
    sp.run([sys.executable,"-Bu",str(SRC/"queue38.py"),action,name,"--slots",str(slots)],check=True)


def follow(upstream,names,slots):
    # Wait on the real dispatcher lock. Verify the complete upstream graph and exit on failure.
    with check_unlocked():
        call("verify",upstream,slots)
    for k in names:
        print("next",k,flush=True)
        call("run",k,slots)
        call("verify",k,slots)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action",choices=["plan","after"])
    ap.add_argument("stages",nargs="+")
    ap.add_argument("--slots",default=4,type=int)
    v = ap.parse_args()
    if v.action=="plan":
        assert v.stages==["forecast"]
        forecast_graph()
    else:
        assert len(v.stages)>=2
        follow(v.stages[0],v.stages[1:],v.slots)
