"""P15 training on shared parent and counterfactual schedules. No evaluation responses."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from p15_data import WORK,ROOT,OUT,BLOCK,record,now,locked,fam,read
from fork.p15_world import (BASE,ABLATIONS,SIZES,SEEDS,WorldFork,BRANCH,
        inputs,supervision,objective,rms,costs)

MODELS=WORK/"weights"
BATCH=32
STEPS=1024
BRANCHES=8


def schedule(seed,steps=STEPS):
    rng=np.random.default_rng([151219,seed])
    rows=[]
    while len(rows)*256<steps:
        orders=rng.random((1024,8)).argsort(1)
        ids=np.stack([rng.permutation(1024) for _ in range(8)],1)
        rows.append((ids*8+np.take_along_axis(orders,ids,axis=0)).T.reshape(-1,BATCH))
    ix=np.concatenate(rows)[:steps]
    assert (np.diff(np.sort(ix//8,axis=1),axis=1)>0).all()
    # Plan zero and one randomly chosen continuation for each first action.
    tail=rng.integers(7,size=(steps,BATCH,7))
    tail[:,:,0]=rng.integers(1,7,size=(steps,BATCH))
    plan=np.concatenate((np.zeros((*ix.shape,1),int),np.arange(7)*7+tail),-1)
    assert (np.diff(plan,axis=-1)>0).all()
    return ix,plan


def branch_slice(x,ids):
    return {k:(v[:,:,ids] if k in BRANCH else v) for k,v in x.items()}


def prepare(d):
    raw={k:torch.as_tensor(v,device="cuda") for k,v in d.items()}
    x=inputs(raw)
    y=supervision(raw)
    # Only branch features which are naturally in a bounded range are packed.
    for k in ("ev","info","influence"):
        x[k]=x[k].half()
    return x,y


def matrices(split,pilot=False):
    batches=[prepare(d) for d in read(split,pilot)]
    groups=[]
    for items in zip(*batches):
        out={k:torch.cat([v[k] for v in items]) for k in items[0]}
        assert all(torch.isfinite(t).all() for t in out.values())
        groups.append(out)
    return tuple(groups)


def sample(data,idx,actions):
    x,y=data
    pair=idx[:,None]*49+actions
    def take(z):
        # First dimension of each gathered candidate is history × plan.
        a=z.permute(0,2,1,*range(3,z.ndim))
        result=a[idx[:,None],actions]
        return result.transpose(1,2).float()
    features={k:(take(v) if k in BRANCH else v.index_select(0,idx)) for k,v in x.items()}
    labels={k:(v.flatten(0,1)[pair] if k in ("y","future") else v.index_select(0,idx)) for k,v in y.items()}
    return features,labels


def signature():
    paths=[Path(__file__),ROOT/"tools/fork/p15_world.py",ROOT/"tools/p15_data.py"]
    markers=sorted((WORK/"data/train").glob("part_*.done"))
    assert len(markers)==128
    return hashlib.sha256(json.dumps([fam.digest(p) for p in paths+markers]).encode()).hexdigest()


def config(size,kind,seed):
    ix,actions=schedule(seed)
    sig=signature()
    return dict(size=size,kind=kind,seed=seed,steps=STEPS,batch=BATCH,branches=BRANCHES,source=sig,
                lr=.00045,weight_decay=.01,clip=2.,device_io=False,
                sampling=hashlib.sha256(ix.astype("<i8").tobytes()+actions.astype("u1").tobytes()).hexdigest())


def save(path,values):
    tmp=path.with_suffix(".tmp")
    torch.save(values,tmp)
    tmp.replace(path)


def train_one(data,size,kind,seed,bench=False):
    folder=MODELS/f"{size}_{kind}_{seed}"
    cfg=config(size,kind,seed)
    done=folder/"train.done"
    last=folder/"last.pt"
    steps=72 if bench else STEPS
    if not bench and done.exists():
        saved=json.loads(done.read_text())
        assert saved["config"]==cfg and saved["exit"]==0 and saved["checkpoint"]==fam.digest(last)
        return saved
    torch.manual_seed(seed)
    net=WorldFork(size,kind).cuda().train()
    nparam=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],
                          capturable=True,fused=True)
    start,curve,elapsed=0,[],0.
    if not bench and last.exists():
        prev=torch.load(last,map_location="cuda",weights_only=True)
        assert prev["config"]==cfg
        opt.load_state_dict(prev["optimizer"])
        net.load_state_dict(prev["net"])
        curve,start,elapsed=prev["trace"],prev["step"],prev["elapsed"]
        del prev
    ix,plan=schedule(seed,steps)
    if bench:
        ix%=len(data[0]["history"])
    else:
        assert np.all(np.bincount(ix.ravel())==STEPS//256)
    draws=torch.from_numpy(ix).cuda()
    paths=torch.from_numpy(plan).cuda()
    idx=torch.zeros_like(draws[0])
    selected=torch.zeros_like(paths[0])
    graph=None
    def update():
        opt.zero_grad(set_to_none=True)
        x,y=sample(data,idx,selected)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            result=net(x)
        loss=objective(result,y,kind)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["clip"])
        opt.step()
        return torch.stack((loss.detach(),grad.detach()))
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    for step in range(start,steps):
        idx.copy_(draws[step])
        selected.copy_(paths[step])
        if step-start<8:
            values=update()
        elif graph is None:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                values=update()
            graph.replay()
        else:
            graph.replay()
        if bench and step==19:
            torch.cuda.synchronize()
            steady=time.monotonic()
        if (step+1)%128==0 or step+1==steps:
            loss,g=values.tolist()
            assert np.isfinite(loss+g) and g>0,(loss,g)
            elapsed+=time.monotonic()-t
            curve.append(dict(step=step+1,loss=loss,gradient=g,seconds=elapsed,
                         MiB=torch.cuda.max_memory_allocated()/2**20))
            if not bench:
                save(last,dict(config=cfg,net=net.state_dict(),optimizer=opt.state_dict(),step=step+1,
                     trace=curve,elapsed=elapsed))
                record(folder/"heartbeat.json",dict(step=step+1,updated=now(),loss=loss))
                if (step+1)%512==0:
                    print(size,kind,seed,step+1,round(loss,4),round(elapsed,2),flush=True)
            t=time.monotonic()
    assert {int(v["step"]) for v in opt.state_dict()["state"].values()}=={steps}
    if bench:
        return dict(size=size,kind=kind,parameters=nparam,seconds=elapsed,ms=(time.monotonic()-steady)*1000/52,
                    peak=curve[-1]["MiB"],loss=loss,gradient=g)
    result=dict(config=cfg,trace=curve,parameters=nparam,checkpoint=fam.digest(last),exit=0)
    record(done,result)
    return result


def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_bf16_supported()
    print("matrix load",now(),torch.__version__,flush=True)
    data=matrices("train",pilot=args.bench)
    print("ready",now(),len(data[0]["history"]),torch.cuda.memory_allocated()/2**20,flush=True)
    rows=[]
    for seed in args.seeds:
        for size in args.sizes:
            for kind in args.kinds:
                name=f"{size}_{kind}_{seed}"
                with locked((WORK/"bench"/name) if args.bench else MODELS/name):
                    out=train_one(data,size,kind,seed,args.bench)
                    if args.bench:
                        rows.append(out)
                        print(out,flush=True)
                        record(WORK/"bench"/"measurements.json",rows)
                torch.cuda.empty_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--sizes",nargs="+",choices=list(SIZES),default=list(SIZES))
    cli.add_argument("--kinds",nargs="+",choices=BASE+ABLATIONS,default=BASE)
    cli.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=SEEDS)
    cli.add_argument("--bench",action="store_true")
    main(cli.parse_args())
