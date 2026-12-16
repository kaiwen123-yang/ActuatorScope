"""Matched parent batches, persistent per-model optimizer and final-only exports."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from p14_data import WORK,ROOT,code,read,locked,record,now,fam,WIDTH
from p11_train import checkpoint
from fork.p14_model import KINDS,ActionFork,objective,choose,TIE

SEEDS=(5101,5102,5103)
STEPS=2048
BATCH=64
MODELS=WORK/"models"


def schedule(seed):
    rng=np.random.default_rng(seed)
    batches=[]
    for _ in range(STEPS//8):
        ids=rng.permutation(512)
        slot=rng.integers(8*12,size=512)
        batches.append((ids*96+slot).reshape(8,BATCH))
    z=np.concatenate(batches)
    assert z.shape==(STEPS,BATCH) and np.all(np.bincount((z//96).ravel())==256)
    return z


def signature():
    src=[Path(__file__),ROOT/"tools/fork/p14_model.py"]
    sources=code()
    for p in src:
        sources[p.name]=fam.digest(p)
    markers=[fam.digest(p) for p in sorted((WORK/"data/train").glob("part_*.done"))]
    assert len(markers)==128
    return hashlib.sha256(json.dumps([sources,markers,str(torch.__version__)],sort_keys=True).encode()).hexdigest()


def tensors():
    d=read("train")
    return tuple(torch.as_tensor(d[k].reshape(-1,WIDTH if k=="features" else 7),
               device="cuda",dtype=torch.float32) for k in ("features","bill","follow","fixed"))


def test(x,b,c,f):
    order=[3,2,0,5,4,1,6]
    for k in KINDS:
        torch.manual_seed(5101)
        model=ActionFork(k).cuda()
        y=model(x,b)
        assert torch.equal(choose(y,b),b.argmin(1))
        objective(y,c,k).backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        assert g.isfinite() and g>0
        with torch.no_grad():
            model.score.weight.normal_(std=.1)
            expected=model(x,b)
            q=x[:,288:456].reshape(-1,7,24)[:,order].flatten(1)
            z=x[:,456:].reshape(-1,7,12)[:,order].flatten(1)
            xx=torch.cat((x[:,:288],q,z),1)
            torch.testing.assert_close(model(xx,b[:,order]),expected[:,order])
            a=x.clone()
            a[:,6:288:24]=0.
            assert model(a,b).isfinite().all()
        print("PASS",k,"grad norm",float(g),flush=True)


def export(model,path):
    # Insertion order follows the explicitly named weights. Header offsets
    # allow the native reader to locate each matrix without a torch runtime.
    offsets={}
    arrays=[]
    start=0
    for name,v in model.state_dict().items():
        a=v.detach().cpu().float().numpy().ravel()
        offsets[name]=[start,*v.shape]
        start+=len(a)
        arrays.append(a)
    np.concatenate(arrays).astype("<f4").tofile(path/"weights.bin")
    record(path/"layout.json",offsets)


def train(kind,seed,d,sig,folder):
    plan=schedule(seed)
    cfg=dict(kind=kind,seed=seed,steps=STEPS,batch=BATCH,signature=sig,
             batch_sha=hashlib.sha256(plan.astype("<i8").tobytes()).hexdigest(),tie=TIE)
    done=folder/"train.done"
    if done.exists():
        m=json.loads(done.read_text())
        assert m["config"]==cfg and m["exit"]==0
        assert all(fam.digest(folder/k)==v for k,v in m["sha"].items())
        return
    torch.manual_seed(seed)
    net=ActionFork(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005,capturable=True,fused=True)
    rows=torch.as_tensor(plan,device="cuda")
    ix=torch.zeros(BATCH,dtype=torch.long,device="cuda")
    last=folder/"last.pt"
    start,trace,elapsed=0,[],0.
    if last.exists():
        record0=torch.load(last,map_location="cuda",weights_only=True)
        assert record0["config"]==cfg
        net.load_state_dict(record0["model"])
        opt.load_state_dict(record0["opt"])
        start,trace,elapsed=record0["step"],record0["curve"],record0["elapsed"]
    x,b,follow,fixed=d
    y=fixed if kind=="fixed" else follow
    def update():
        opt.zero_grad(set_to_none=True)
        value=net(x.index_select(0,ix),b.index_select(0,ix))
        loss=objective(value,y.index_select(0,ix),kind)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        return torch.stack((loss.detach(),norm.detach()))
    graph=None
    begin=monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i in range(start,STEPS):
        ix.copy_(rows[i])
        if i-start<8:
            traceval=update()
        elif graph is None:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                traceval=update()
            graph.replay()
        else:
            graph.replay()
        if (i+1)%256==0:
            loss,grad=traceval.tolist()
            assert np.isfinite(loss+grad)
            elapsed+=monotonic()-begin
            trace.append(dict(step=i+1,loss=loss,grad=grad,seconds=elapsed,
                         peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            checkpoint(last,dict(config=cfg,step=i+1,model=net.state_dict(),
                                 opt=opt.state_dict(),curve=trace,elapsed=elapsed))
            record(folder/"heartbeat.json",dict(step=i+1,updated=now()))
            begin=monotonic()
    assert {int(v["step"]) for v in opt.state_dict()["state"].values()}=={STEPS}
    export(net,folder)
    record(folder/"curve.json",trace)
    hashes={k:fam.digest(folder/k) for k in ("curve.json","weights.bin","layout.json","last.pt")}
    record(done,dict(config=cfg,exit=0,sha=hashes,parameters=sum(v.numel() for v in net.parameters())))
    print("finished",kind,seed,"seconds",round(elapsed,2),"parameters",
          sum(v.numel() for v in net.parameters()),flush=True)


def main(seeds):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    sig=signature()
    d=tensors()
    test(*(a[::127][:64] for a in d))
    for seed in seeds:
        for kind in KINDS:
            folder=MODELS/f"{kind}_{seed}"
            with locked(folder):
                train(kind,seed,d,sig,folder)
            torch.cuda.empty_cache()
    if all((MODELS/f"{k}_{s}/train.done").exists() for s in SEEDS for k in KINDS):
        record(MODELS/"final.done",dict(signature=sig,steps=STEPS,seeds=SEEDS,kinds=KINDS,exit=0))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    main(p.parse_args().seeds)
