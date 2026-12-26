"""Finite groups of complete rollouts. Keep the plant and its replay out of the decision call."""
from pathlib import Path
import sys
import time
import numpy as np
import torch as t
from core38 import D,DOC,SEEDS,read,write,sha,signed,checked,save,load
from latent_data38 import N,POLICY
import latent_planner38 as planner
import episode38
import closed38 as sim

ROOT=N/"control"
PLAN=DOC/"latent_loops.json"


def paths(key,tag,lag,menu,layer):
    path=ROOT/key/(tag+"_"+str(lag)+"_"+menu+"_"+layer+".npz")
    return path,path.with_suffix(".sum.npz"),path.with_suffix(".json")


def design():
    from model38 import METHODS as PREVIOUS
    graph={}
    for seed_id in range(3):
        for name in planner.ALL:
            seeds=planner.MODELS[name]
            if seed_id>=len(seeds):
                continue
            seed=seeds[seed_id]
            model=planner.npred.actual_name(name)
            dependency="n_unique"
            if model in PREVIOUS:
                dependency=f"train_{seed}_{PREVIOUS.index(model)}_{model}"
            elif name in planner.FRESH:
                dependency=f"nmodel_{model}_{seed}"
            variants=[list(tup)for tup in planner.variants(name)]
            graph[f"{name}_{seed}"]=dict(name=name,seed=seed,variants=variants,after=dependency)
    assert len(graph)==46 and sum(len(x["variants"]) for x in graph.values())==396
    return graph


def check(f,g,meta,version=None):
    r=read(meta)
    assert sha(f)==r["path"] and sha(g)==r["ledger"]
    if version is not None:
        assert version==r["version"]
    return sha(meta)


def version(job):
    return dict(graph=sha(PLAN),program=planner.code(),worker=sha(__file__),data=sha(N/"results/split.json"),
                parameters=planner.signature(job["name"],job["seed"]))


def run(key):
    plan=read(PLAN)
    assert plan==design()
    assert read(ROOT/"pilot.json")["sources"]==planner.code()
    job=plan[key]
    m,seed=job["name"],job["seed"]
    planner.npred.setup()
    net=planner.make(m,seed)
    stamp=version(job)
    for tag in POLICY:
        v=planner.old.visible(tag)
        h=checked(tag,"teacher",("x","z","noise","past"))
        for lag,menu,layer in job["variants"]:
            f,g,meta=paths(key,tag,lag,menu,layer)
            if meta.exists():
                check(f,g,meta,stamp)
                continue
            tic=time.monotonic()
            trial=episode38.episode(tag,m,net,lag,(menu,layer),v,h,planner.solve)
            save(f,**trial)
            locked=sha(f)
            # Only the completed policy may be scored under alternate continuations.
            ledger=episode38.replay(tag,load(f),v,h,lag)
            save(g,**ledger)
            write(meta,dict(version=stamp,path=locked,ledger=sha(g),tag=tag,lag=lag,menu=menu,
                    layer=layer,parents=len(v["cmd"])//2,peak_mib=int(t.cuda.max_memory_allocated()//2**20),
                    wall_s=time.monotonic()-tic))
            print(key,tag,lag,menu,layer,round(time.monotonic()-tic,3),flush=True)
    assert version(job)==stamp


if __name__=="__main__":
    if sys.argv[1]=="plan":
        graph=design()
        write(PLAN,graph)
        print("grouped",len(graph),sum(len(v["variants"])*len(POLICY) for v in graph.values()))
    else:
        run(sys.argv[1])
