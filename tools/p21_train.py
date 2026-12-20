"""Resumable CUDA training only on 19122001; evaluation is a separate program."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from fork.p21_model import Actuator, KINDS, SIZES, loss
from p21_cache import SIG,HERE
from p21_data import FEATURES,read
from p19_bench import digest,require,store_json

SEEDS=(5101,5102,5103)
STEPS=2048
BATCH=128
BASE=("guided","matched","plain","gru")
CODES=[Path(__file__),HERE/"p21_data.py",HERE/"fork/p21_encoder.py",
       HERE/"fork/p21_model.py",HERE/"fork/p15_world.py"]


def settings(root):
    return dict(history=SIG,data=digest(root/"data.json"),
                software={p.name:digest(p) for p in CODES},seeds=list(SEEDS),
                batch=BATCH,steps=STEPS,base=list(BASE),small=list(KINDS),hardware=False,
                realtime=False,lr=.00045,wd=.01,train=19122001,dev=19122002)


def ordering(seed):
    # For every epoch visit each parent x preload x drive x layer once.
    # No two examples of the same parent share a step.
    rng=np.random.default_rng(seed)
    orders=[]
    for _ in range(STEPS//256):
        perm=rng.random((1024,32)).argsort(1)
        for t in range(32):
            p=rng.permutation(1024)
            orders.append(p*32+perm[p,t])
    ids=np.ascontiguousarray(orders,np.int64).reshape(STEPS,BATCH)
    assert (np.diff(np.sort(ids//32,axis=1),axis=1)>0).all()
    assert (np.bincount(ids.ravel(),minlength=32768)==8).all()
    return ids


def queue():
    return [(s,k,seed) for s,ks in (("small",KINDS),("base",BASE)) for k in ks for seed in SEEDS]


def train_arrays(root):
    data=read(root,"train",[*FEATURES,"y","ref","theta"])
    out={k:torch.tensor(np.asarray(v),dtype=torch.float32,device="cuda") for k,v in data.items()}
    out["ref"]=out["ref"][:,::5].contiguous()
    assert out["ref"].shape==(32768,40)
    out["mask"]=torch.ones((32768,6),device="cuda")
    out["mask"][::4,1]=0 # L1 uses viscous-only friction; exclude inactive label from loss.
    return out


def train(root,data,task,pilot=False):
    size,kind,seed=task
    name=f"{size}_{kind}_{seed}"
    folder=root/("pilot" if pilot else "run")/name
    folder.mkdir(parents=True,exist_ok=True)
    resume=folder/"state.pt"; final=folder/"final.pt"; marker=folder/"done.json"
    indices=ordering(seed)
    cfg=dict(settings=settings(root),name=name,order=hashlib.sha256(indices.tobytes()).hexdigest())
    if marker.exists():
        old=json.loads(marker.read_text())
        require(old["cfg"]==cfg and old["sha"]==digest(final),"checkpoint changed")
        print("reused",name,flush=True)
        return
    torch.manual_seed(seed)
    model=Actuator(kind,size).cuda()
    # Hold the readout initialization fixed even for the recurrent encoder.
    torch.manual_seed(seed+500)
    for mod in (model.delta,model.coeff,model.basis[0],model.basis[-1]):
        mod.reset_parameters()
    opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.01,fused=True,capturable=True)
    ids=torch.tensor(indices,device="cuda")
    start=0
    history=[]
    if resume.exists():
        ckpt=torch.load(resume,map_location="cuda",weights_only=True)
        require(ckpt["cfg"]==cfg,"resume mismatch")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start=ckpt["step"]
        history=ckpt["history"]
        del ckpt
    stop=64 if pilot else STEPS
    idx=torch.zeros(BATCH,device="cuda",dtype=torch.long)
    scales=torch.tensor([.02,.5,.25],device="cuda")
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    def step():
        opt.zero_grad(set_to_none=True)
        b={k:torch.index_select(t,0,idx) for k,t in data.items()}
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result=model({k:b[k] for k in FEATURES})
        objective=loss(result,dict(y=b["y"],theta=b["theta"],ref=b["ref"],mask=b["mask"],scales=scales))
        objective.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=True)
        opt.step()
        return torch.stack([objective.detach(),norm.detach()])
    # Warm-up steps are actual minibatches; capture itself is not an optimizer step.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for it in range(start,min(start+4,stop)):
            idx.copy_(ids[it])
            check=step()
    torch.cuda.current_stream().wait_stream(stream)
    end=min(start+4,stop)
    if end<stop:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            check=step()
        for it in range(end,stop):
            idx.copy_(ids[it])
            g.replay()
            if (it+1)%128==0 or it+1==stop:
                pair=check.cpu().tolist()
                require(np.isfinite(pair).all(),"nonfinite training")
                actual=int(next(iter(opt.state.values()))["step"].item())
                require(actual==it+1,"optimizer count")
                history.append([actual,*pair])
                store_json(folder/"progress.json",dict(name=name,step=actual,loss=pair[0],norm=pair[1]))
                if not pilot and (it+1)%512==0 and it+1<stop:
                    temp=resume.with_suffix(".tmp")
                    torch.save(dict(cfg=cfg,step=actual,model=model.state_dict(),opt=opt.state_dict(),
                                    history=history),temp)
                    temp.replace(resume)
    torch.cuda.synchronize()
    require(all(torch.isfinite(v).all().item() for v in model.parameters()),"weights")
    tmp=final.with_suffix(".tmp")
    torch.save(model.state_dict(),tmp)
    tmp.replace(final)
    meta=dict(cfg=cfg,sha=digest(final),steps=stop,history=history,
              params=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-begin,
              peak=int(torch.cuda.max_memory_allocated()),resumed_at=start)
    store_json(marker,meta)
    print(name,stop,history[-1],round(meta["seconds"],2),meta["peak"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--pilot",action="store_true")
    args=cli.parse_args()
    require(0<=args.worker<args.jobs,"bad shard")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.09)
    pack=train_arrays(args.root)
    tasks=queue()[args.worker::args.jobs]
    if args.pilot:
        tasks=[("small","guided",5101),("base","gru",5101),("base","guided",5101)]
    for task in tasks:
        train(args.root,pack,task,args.pilot)
