"""Exploratory shared four-world scorers. 22122001 calibrates, 24122001 is already open."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn

from p19_bench import digest, store_json
from p24_generate import CAL, NEW, VIEWS
from p24_infer import verify_source, SEEDS

VARIANTS = ("weight","history","menu")
STEPS = 160


def effect(x):
    return x[...,1:,:]-x[...,:1,:]


def features(p,w,info,errors,world):
    # Symmetric over physical hypotheses. Summaries of the additional blind fits
    # are invariant to an independent permutation of their world indices.
    logw = np.log(w.clip(1.e-12))
    logp = np.log(p.clip(1.e-8))
    diff = logp-(w[...,None]*logp).sum(1,keepdims=True)
    e = np.log1p(errors[:,1])
    shared = np.column_stack([np.log1p(info.mean(-1)), e.min(1), e.mean(1), e.std(1)])
    hist = np.concatenate([logw[...,None],logp,diff,np.repeat(shared[:,None],4,axis=1)],axis=2)
    q = effect(world)
    center = (w[:,:,None,None]*q).sum(1,keepdims=True)
    d = q-center
    def size(t):
        return np.sqrt(np.mean(t**2,axis=(-1,-2)))
    cross = np.mean(d*center,axis=(-1,-2))/(size(d)*size(center)+1.)
    extra = np.stack([np.log1p(size(q)),np.log1p(size(d)),cross,
                      np.log1p(size(d[...,:50])),np.log1p(size(d[...,50:])),
                      np.log1p(size(np.diff(q,axis=-1)))],axis=2)
    return np.concatenate([hist,extra],axis=2),hist.shape[2]


def read(root,seed,view,hashes):
    rows = []
    for i in range(0,256,32):
        p = root/f"{seed}_{i:04}.npz"
        if p.name not in hashes:
            hashes[p.name] = verify_source(p,seed,i)
        with np.load(p,allow_pickle=False) as f:
            w = f[view+"_weights"].astype(float)
            q = 1000*f[view+"_world"][...,0].astype(float)
            x,h = features(f[view+"_params"].astype(float), w, f[view+"_info"].astype(float),
                           f[view+"_errors"].astype(float), q)
            expected = [[seed,j,k,l] for j in range(i,i+32) for k in range(2) for l in range(4)]
            np.testing.assert_array_equal(f["key"],expected)
            if not i:
                perm = [1,3,2,0]
                xx,_ = features(f[view+"_params"][:,perm].astype(float),w[:,perm],
                                f[view+"_info"].astype(float),f[view+"_errors"][:,:,::-1].astype(float),
                                q[:,perm][:,:,[0,6,5,4,3,2,1]])
                np.testing.assert_allclose(x[:,perm],xx,atol=1e-8)
            rows.append((x,w,q,1000*f["ref"]))
    return [np.concatenate(k) for k in zip(*rows)],h


def labels(root,seed):
    data = []
    for i in range(0,256,32):
        with np.load(root/f"{seed}_{i:04}.npz",allow_pickle=False) as f:
            data.append((1000*f["y"][...,0].astype(float),f["score"]))
    return [np.concatenate(k) for k in zip(*data)]


def learn(cal,truth,dim,seed):
    x,w,q,_ = cal
    mu = x.mean((0,1))
    sd = x.std((0,1)).clip(1.e-6)
    def inputs(z):
        return torch.tensor(((z-mu)/sd).clip(-6,6)[:,:,:dim],dtype=torch.float32)
    err = (effect(q)-effect(truth)[:,None]).reshape(len(q),4,-1)
    gram = torch.from_numpy((err@err.transpose(0,2,1))/err.shape[2])
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(dim,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    tx = inputs(x)
    prior = torch.from_numpy(np.log(w.clip(1e-12)))
    def prob(t,logp):
        return (logp+2*net(t).squeeze(-1).double().tanh()).softmax(1)
    trace = []
    for step in range(STEPS):
        a = prob(tx,prior)
        sq = (a*(gram@a.unsqueeze(2)).squeeze(2)).sum(1)
        loss = torch.sqrt(sq.clamp_min(0)+1.e-6).mean()
        if step in (0,20,80):
            trace.append(float(loss.detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    @torch.no_grad()
    def predict(z,p):
        result = prob(inputs(z),torch.from_numpy(np.log(p.clip(1e-12)))).numpy()
        assert np.isfinite(result).all() and np.min(result)>=0
        np.testing.assert_allclose(result.sum(1),1.)
        return result
    last = predict(x,w)
    trace.append(float(np.sqrt(np.mean(((err*last[:,:,None]).sum(1))**2,axis=1)+1.e-6).mean()))
    return predict,sum(p.numel() for p in net.parameters()),trace


def run(root,view,hashes):
    cal,h = read(root,CAL,view,hashes)
    truth,_ = labels(root,CAL)
    (x,w,q,ref),hd = read(root,NEW,view,hashes)
    assert hd==h
    weights,params,history = {},{},{}
    for k,dim in zip(VARIANTS,(1,h,x.shape[-1])):
        for seed in SEEDS:
            f,params[k],history[f"{k}_{seed}"] = learn(cal,truth,dim,seed)
            weights[f"{k}_{seed}"] = f(x,w)
    # Benchmarks using the prior only. Positive sharpening and a flat mixture.
    weights["grid"] = w
    weights["flat"] = np.ones_like(w)/4
    weights["squared"] = w**2/(w**2).sum(1,keepdims=True)
    scores = []
    picks = []
    for z in weights.values():
        est = (z[:,:,None,None]*q).sum(1)
        picks.append(np.argmin(np.mean((est-ref[:,None])**2,axis=2),axis=1))
    target,cost = labels(root,NEW)
    for z,j in zip(weights.values(),picks):
        e = (z[:,:,None,None]*q).sum(1)-target
        scores.append(np.column_stack([np.sqrt(np.mean(effect(e)**2,axis=(1,2))),
                       np.sqrt(np.mean(e**2,axis=(1,2))),cost[np.arange(len(j)),j]-cost.min(1),
                       np.abs(z-w).sum(1)*.5]))
    return np.stack(scores),list(weights),params,history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    arrays,inputs,training = {},{},{}
    for v in VIEWS:
        values,names,params,training[v] = run(a.root,v,inputs)
        arrays[v] = values.astype("f")
        print("PASS",v,values.shape,params,flush=True)
    path = a.out/"p24_worlds.npz"
    np.savez_compressed(path,names=np.array(names),**arrays)
    store_json(path.with_suffix(".json"),dict(code=digest(Path(__file__)),sha=digest(path),
              sources=inputs,cal=CAL,test=NEW,steps=STEPS,seeds=list(SEEDS),params=params,train_rms=training,hardware=False))


if __name__=="__main__":
    main()
