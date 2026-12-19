"""Additional, explicitly exploratory equal-exposure study, preserving the earlier 2-pass lock."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from p15_train import (ROOT,OUT,WORK,BASE,SEEDS,STEPS,WorldFork,now,record,locked,fam,
                       save,prepare,sample,objective)
import p15_more as previous

DEPTH=WORK/"depth"
MODELS=DEPTH/"models"
SCALES=("1440k","14400k")
FINAL=8192
PREFIX=2048


def schedule(seed):
    schedules=[previous.schedule(seed+n*100000) for n in range(4)]
    ix,p=(np.concatenate(z) for z in zip(*schedules))
    assert ix.shape==(FINAL,32) and np.all(np.bincount(ix.ravel())==8)
    assert (np.diff(np.sort(ix//8,axis=1),axis=1)>0).all()
    return ix,p


def matrix():
    # Keep the original cached fork inputs and use exactly the previous order.
    for i,block in enumerate(previous.batches()):
        x,y=prepare(block)
        if i==0:
            result=[{k:v.new_empty((32768,*v.shape[1:])) for k,v in row.items()} for row in (x,y)]
        for d,source in zip(result,(x,y)):
            for k,v in source.items():
                d[k][64*i:64*(i+1)].copy_(v)
        if i%64==0: record(DEPTH/("loading_"+str(os.getpid())+".json"),dict(block=i,time=now()))
    assert i==511 and all(torch.isfinite(v).all() for row in result for v in row.values())
    return result


def fit_one(data,seed,size,kind,folder,lock):
    before=previous.MODELS/folder.name
    recorded=lock["models"]["more_"+folder.name]
    prior=recorded["config"]
    assert recorded["checkpoint"]==fam.digest(before/"last.pt")
    ix,actions=schedule(seed)
    digest=lambda n:hashlib.sha256(ix[:n].astype("<i8").tobytes()+actions[:n].astype("u1").tobytes()).hexdigest()
    assert digest(PREFIX)==prior["sampling"]
    cfg=dict(prior,steps=FINAL,origin=recorded["checkpoint"],sampling=digest(FINAL),
             driver=fam.digest(Path(__file__)))
    last=folder/"last.pt"
    done=folder/"train.done"
    if done.is_file():
        meta=json.loads(done.read_text())
        assert meta["config"]==cfg and meta["checkpoint"]==fam.digest(last) and meta["exit"]==0
        return
    base=last if last.exists() else before/"last.pt"
    state=torch.load(base,weights_only=True,map_location="cuda")
    assert state["config"]==(cfg if base==last else prior)
    net=WorldFork(size,kind).cuda()
    net.load_state_dict(state["net"])
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],fused=True,capturable=True)
    opt.load_state_dict(state["optimizer"])
    start,curve,elapsed=state["step"],state["trace"],state["elapsed"]
    assert curve[:16]==recorded["trace"]
    del state
    assert {int(v["step"]) for v in opt.state_dict()["state"].values()}=={start}
    draws=torch.from_numpy(ix).cuda()
    path=torch.from_numpy(actions).cuda()
    ids=torch.zeros_like(draws[0])
    selected=torch.zeros_like(path[0])
    def update():
        opt.zero_grad(set_to_none=True)
        x,y=sample(data,ids,selected)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result=net(x)
        loss=objective(result,y,kind)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"])
        opt.step()
        return torch.stack([loss.detach(),g.detach()])
    graph=None
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    for step in range(start,FINAL):
        ids.copy_(draws[step])
        selected.copy_(path[step])
        if step-start<8:
            val=update()
        elif graph is None:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                val=update()
            graph.replay()
        else: graph.replay()
        if (step+1)%128==0:
            loss,g=val.tolist()
            assert np.isfinite(loss+g) and g>0
            elapsed+=time.monotonic()-t
            curve.append(dict(step=step+1,loss=loss,gradient=g,seconds=elapsed,
                        MiB=torch.cuda.max_memory_allocated()/2**20))
            if (step+1)%512==0:
                assert all(int(v["step"])==step+1 for v in opt.state_dict()["state"].values())
                save(last,dict(net=net.state_dict(),optimizer=opt.state_dict(),config=cfg,
                        step=step+1,trace=curve,elapsed=elapsed))
                if step+1==4096: save(folder/"four.pt",dict(net=net.state_dict(),step=4096,config=cfg))
            record(folder/"heartbeat.json",dict(step=step+1,time=now(),loss=loss))
            if (step+1)%2048==0:
                print(size,kind,seed,step+1,round(loss,3),round(elapsed,2),flush=True)
            t=time.monotonic()
    record(done,dict(config=cfg,trace=curve,checkpoint=fam.digest(last),
            parameters=sum(p.numel() for p in net.parameters()),four=fam.digest(folder/"four.pt"),exit=0))


def run(sizes):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    policy=json.loads((WORK/"evaluation.lock").read_text())
    assert fam.digest(WORK/"evaluation.lock")==fam.digest(OUT/"p15_model_receipt.json")
    assert all(fam.digest(ROOT/"tools"/k)==policy["source"][k] for k in ("p15_train.py","p15_more.py","p15_data.py"))
    assert [fam.digest(x) for x in sorted((WORK/"data/additional").glob("part_*.done"))]==policy["extra_data"]
    data=matrix()
    print("matrix",torch.cuda.memory_allocated()/2**20,flush=True)
    for seed in SEEDS:
        for size in sizes:
            for kind in BASE:
                path=MODELS/f"{size}_{kind}_{seed}"
                with locked(path):
                    fit_one(data,seed,size,kind,path,policy)
                torch.cuda.empty_cache()
    record(DEPTH/("_".join(sizes)+".done"),dict(exit=0,sizes=sizes))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("size",nargs="+",choices=SCALES)
    a=cli.parse_args()
    DEPTH.mkdir(exist_ok=True,parents=True)
    run(a.size)
