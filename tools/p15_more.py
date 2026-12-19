"""Additional 3,072 development parents. Keep training budget fixed at 2,048 steps."""
import argparse
import json
import hashlib
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p15_data import WORK,SPLITS,run,fam,record,locked,read

ADDED=(15121905,3072)
MODELS=WORK/"more_models"


def schedule(seed,steps=2048):
    assert steps==2048
    rng=np.random.default_rng([151219,seed,4])
    out=[]
    for _ in range(2):
        order=rng.random((4096,8)).argsort(1)
        ids=np.stack([rng.permutation(4096) for _ in range(8)],1)
        out.append((ids*8+np.take_along_axis(order,ids,axis=0)).T.reshape(-1,32))
    ix=np.concatenate(out)
    assert (np.bincount(ix.ravel())==2).all() and (np.diff(np.sort(ix//8,axis=1),axis=1)>0).all()
    tail=rng.integers(7,size=(steps,32,7))
    tail[:,:,0]=rng.integers(1,7,size=(steps,32))
    paths=np.concatenate((np.zeros((*ix.shape,1),int),np.arange(7)*7+tail),-1)
    return ix,paths


def batches():
    yield from read("train")
    with patch.dict(SPLITS,{"additional":ADDED}):
        yield from read("additional")


def train_model(t,full,size,kind,seed,source):
    """The extended set comprises two complete passes instead of eight."""
    import torch
    base=MODELS/f"{size}_{kind}_{seed}"
    last=base/"last.pt"
    marker=base/"train.done"
    cfg=t.config(size,kind,seed)
    assert cfg["source"]==source and cfg["steps"]==2048
    if marker.is_file():
        m=json.loads(marker.read_text())
        assert m["config"]==cfg and m["checkpoint"]==fam.digest(last) and m["exit"]==0
        return
    torch.manual_seed(seed)
    net=t.WorldFork(size,kind).cuda().train()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],
                          capturable=True,fused=True)
    start,trace,elapsed=0,[],0.
    if last.is_file():
        state=torch.load(last,map_location="cuda",weights_only=True)
        assert state["config"]==cfg
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        start,trace,elapsed=state["step"],state["trace"],state["elapsed"]
        del state
    rows,paths=[torch.from_numpy(a).cuda() for a in schedule(seed)]
    i=torch.zeros_like(rows[0])
    p=torch.zeros_like(paths[0])
    def iteration():
        opt.zero_grad(set_to_none=True)
        x,y=t.sample(full,i,p)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            output=net(x)
        loss=t.objective(output,y,kind)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"])
        opt.step()
        return torch.stack([loss.detach(),grad.detach()])
    graph=None
    torch.cuda.reset_peak_memory_stats()
    tick=time.monotonic()
    for k in range(start,2048):
        i.copy_(rows[k])
        p.copy_(paths[k])
        if k-start<8:
            result=iteration()
        elif graph is None:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result=iteration()
            graph.replay()
        else:
            graph.replay()
        if (k+1)%128==0:
            loss,g=result.tolist()
            assert np.isfinite(loss+g) and g>0
            elapsed+=time.monotonic()-tick
            trace.append(dict(step=k+1,loss=loss,gradient=g,seconds=elapsed,
                         MiB=torch.cuda.max_memory_allocated()/2**20))
            t.save(last,dict(config=cfg,net=net.state_dict(),optimizer=opt.state_dict(),
                        step=k+1,trace=trace,elapsed=elapsed))
            record(base/"heartbeat.json",dict(step=k+1,updated=t.now(),loss=loss))
            if (k+1)%512==0:
                print(size,kind,seed,k+1,round(loss,5),round(elapsed,1),flush=True)
            tick=time.monotonic()
    assert {int(z["step"]) for z in opt.state_dict()["state"].values()}=={2048}
    record(marker,dict(config=cfg,trace=trace,parameters=sum(p.numel() for p in net.parameters()),
                       checkpoint=fam.digest(last),exit=0))


def fit():
    import torch
    import p15_train as t
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    markers=sorted((WORK/"data/additional").glob("part_*.done"))
    assert len(markers)==384
    key=hashlib.sha256((t.signature()+fam.digest(Path(__file__))+"".join(fam.digest(p) for p in markers)).encode()).hexdigest()
    # Fill the final matrices in place, one 64-segment block at a time.
    for i,block in enumerate(batches()):
        x,y=t.prepare(block)
        if i==0:
            full=[{k:v.new_empty((32768,*v.shape[1:])) for k,v in z.items()} for z in (x,y)]
        for dest,src in zip(full,(x,y)):
            for name,v in src.items():
                dest[name][64*i:64*(i+1)].copy_(v)
        if i%32==0:
            record(MODELS/"load.json",dict(block=i,time=t.now()))
    assert i==511 and all(torch.isfinite(v).all() for d in full for v in d.values())
    print("loaded",i+1,torch.cuda.memory_allocated()/2**20,flush=True)
    with patch.multiple(t,MODELS=MODELS,STEPS=2048,schedule=schedule,signature=lambda:key):
        for seed in t.SEEDS:
            for size in ("1440k","14400k"):
                for kind in t.BASE:
                    with locked(MODELS/f"{size}_{kind}_{seed}"):
                        train_model(t,full,size,kind,seed,key)
                    torch.cuda.empty_cache()
    record(MODELS/"complete.json",dict(exit=0,training_parents=4096,updates=18*2048,signature=key))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("generate","fit"))
    cli.add_argument("--worker",type=int,choices=range(6))
    a=cli.parse_args()
    if a.action=="generate":
        with patch.dict(SPLITS,{"additional":ADDED}):
            run("additional",a.worker,6,True)
            run("additional",a.worker,6,False)
    else:
        with locked(MODELS/"driver"):
            fit()
