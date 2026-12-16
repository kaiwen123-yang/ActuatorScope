"""P13N. Train neural readouts on identically timestamped GN4+49 forecasts."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from p13_views import read,WORK,signature,ROOT
from p11_family import digest
from p11_train import batches,checkpoint
from p11_dag import now,record,locked
from fork.p13_model import KINDS,TrustFork,objective,encode_inputs,costs

STEPS = 1280
SEEDS = (5101,5102,5103)
RUN = WORK/"models"


def load_tensors(split,pilot=False):
    shards = []
    max_error = 0.
    for part in read(split,pilot):
        raw = {k:torch.from_numpy(v).cuda() for k,v in part.items()}
        x = encode_inputs(raw)
        delta = 12*torch.tanh(x[-1].sum(-1).reshape_as(raw["signed"])/12.)
        max_error = max(max_error,float((delta-raw["signed"]).abs().max()))
        shards.append((*x,raw["ref"],raw["truth"]))
    print(split,len(shards),"max block projection difference mrad",max_error,flush=True)
    result = tuple(torch.cat(z) for z in zip(*shards))
    assert all(torch.isfinite(x).all() for x in result)
    return result


def self_test():
    raw = {k:torch.from_numpy(v[:6]).cuda() for k,v in next(read("train",True)).items()}
    x = encode_inputs(raw)
    bad = raw["rx"][...,4].bool()
    raw["rx"][...,1].masked_fill_(bad,torch.nan)
    raw["A"].masked_fill_(bad[:,None,:,None,None],torch.nan)
    raw["innovation"].masked_fill_(bad[:,None,:,None],torch.nan)
    for a,b in zip(x,encode_inputs(raw)):
        torch.testing.assert_close(a,b)
    for kind in KINDS:
        torch.manual_seed(5101)
        model = TrustFork(kind).cuda()
        d,w = model(*x)
        measure = objective(x[2],d,w,raw["ref"],raw["truth"],kind)
        measure.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        assert torch.isfinite(norm) and norm>0.
        torch.testing.assert_close(w,raw["weight"],atol=1e-6,rtol=1e-6)
        delta_err = (d-raw["signed"]).abs().max().item()
        assert delta_err<.01,delta_err
        with torch.no_grad():
            model.trust[-1].weight.normal_(std=.1)
            model.quality[-1].weight.normal_(std=.1)
            d,w = model(*x)
            assert torch.count_nonzero(d[:,:,0])==0
            ids = [0,8,17,8,1,4,40,10]
            tok,e,y,p,b = x
            bd = b.reshape(6,4,49,20,12)
            d2,w2 = model(tok,e[:,:,ids],y[:,:,ids],p,bd[:,:,ids].flatten(2,3))
            torch.testing.assert_close(d2,d[:,:,ids],rtol=2e-5,atol=1.e-4)
            torch.testing.assert_close(w,w2)
            future = e.clone()
            future[:,:,1,10:] += .5
            later = bd.clone()
            later[:,:,1,10:] -= .125
            changed,_ = model(tok,future,y,p,later.flatten(2,3))
            torch.testing.assert_close(changed[:,:,:,:10],d[:,:,:,:10])
            assert (changed[:,:,1,10:]-d[:,:,1,10:]).abs().max()>.001
            assert (d.reshape(6,4,7,7,20)[:,:,:,:,0]-d.reshape(6,4,7,7,20)[:,:,:,:1,0]).abs().max()<1.e-4
        print(kind,"loss",float(measure.detach()),"grad",norm.item(),"delta_err",delta_err,flush=True)
    print("PASS causal prefixes, permutations, duplicates, masked inputs, 9 gradients and formula")


def fingerprint():
    paths = [Path(__file__),ROOT/"tools/fork/p13_model.py"]
    for split in ("train","validation"):
        paths.extend(sorted((WORK/split).glob("*.done")))
    return hashlib.sha256(json.dumps([signature(),[digest(p) for p in paths],
                           str(torch.__version__),STEPS],sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def predict(model,arrays):
    fits = []
    for i in range(0,len(arrays[0]),64):
        x = [a[i:i+64] for a in arrays]
        d,w = model(*x[:5])
        y = x[2]+d.repeat_interleave(10,-1)
        j = costs(x[2],d,w,x[5])
        fits.append((j,(w[:,:,None,None]*y).sum(1),w))
    return [torch.cat(t) for t in zip(*fits)]


def train_one(kind,seed,train,valid,sig,path):
    schedule = batches(seed,STEPS)
    assert (np.bincount(schedule.ravel())==10).all()
    assert (np.diff(np.sort(schedule//8,axis=1),axis=1)>0).all()
    config = dict(signature=sig,kind=kind,seed=seed,sample=hashlib.sha256(
        schedule.astype("<i8").tobytes()).hexdigest(),steps=STEPS,batch=32,hardware=False)
    done = path/"train.done"
    if done.is_file():
        meta = json.loads(done.read_text())
        assert meta["config"]==config and meta["exit"]==0
        assert all(digest(path/k)==v for k,v in meta["hashes"].items())
        return
    torch.manual_seed(seed)
    model = TrustFork(kind).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00055,capturable=True,fused=True,weight_decay=.005)
    start,trace,elapsed = 0,[],0.
    last = path/"last.pt"
    if last.exists():
        rec = torch.load(last,weights_only=True,map_location="cuda")
        assert rec["config"]==config
        model.load_state_dict(rec["model"])
        opt.load_state_dict(rec["opt"])
        trace,start,elapsed = rec["curve"],rec["step"],rec["elapsed"]
    rows = torch.as_tensor(schedule,device="cuda")
    ix = torch.zeros(32,dtype=torch.long,device="cuda")
    def update():
        opt.zero_grad(set_to_none=True)
        data = [torch.index_select(a,0,ix) for a in train]
        d,w = model(*data[:5])
        v = objective(data[2],d,w,data[5],data[6],kind)
        v.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        return torch.stack([v.detach(),grad.detach()])
    graph = None
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    for k in range(start,STEPS):
        ix.copy_(rows[k])
        if k-start<6:
            values=update()
        elif graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                values=update()
            graph.replay()
        else:
            graph.replay()
        if (k+1)%128==0:
            tr,grad = values.tolist()
            j,y,w = predict(model,valid)
            error = y-valid[-1]
            delta = error[:,1:]-error[:,:1]
            truth = ((valid[-1]-valid[-2][:,None]).square().mean(-1)).sqrt()
            regret = truth.gather(1,j.argmin(1,keepdim=True))[:,0]-truth.amin(1)
            p,d,r = float(error.square().mean(-1).sqrt().mean()),float(delta.square().mean(-1).sqrt().mean()),float(regret.mean())
            assert np.isfinite(p+d+r+tr+grad)
            elapsed += time.monotonic()-tick
            trace.append(dict(step=k+1,train=tr,gradient=grad,position=p,effect=d,regret=r,
                         seconds=elapsed,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            checkpoint(last,dict(config=config,model=model.state_dict(),step=k+1,
                                 opt=opt.state_dict(),curve=trace,elapsed=elapsed))
            record(path/"heartbeat.json",dict(config=config,step=k+1,updated=now()))
            tick=time.monotonic()
            if (k+1)%640==0:
                print(kind,seed,k+1,"position/effect/regret",p,d,r,flush=True)
    assert {int(v["step"]) for v in opt.state_dict()["state"].values()}=={STEPS}
    j,y,w = predict(model,valid)
    # Store predictions and within-plan costs for the independent scorer.
    np.savez(path/"valid.npz",cost=j.cpu().numpy(),mean=y.cpu().numpy(),weights=w.cpu().numpy())
    record(path/"curve.json",trace)
    record(done,dict(config=config,exit=0,ended=now(),parents=512,validation=128,
           parameters=sum(p.numel() for p in model.parameters()),
           hashes={k:digest(path/k) for k in ("last.pt","valid.npz","curve.json")}))


def main(seeds):
    sig = fingerprint()
    train = load_tensors("train")
    valid = load_tensors("validation")
    failed=[]
    for seed in seeds:
        for name in KINDS:
            path = RUN/f"{name}_{seed}"
            with locked(path):
                try:
                    train_one(name,seed,train,valid,sig,path)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    failed.append(path.name)
                    record(path/("failed_"+str(time.time_ns())+".json"),dict(message=repr(e),time=now()))
            torch.cuda.empty_cache()
    if failed:
        raise SystemExit(str(failed))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if a.test:
        self_test()
    else:
        main(a.seeds)
