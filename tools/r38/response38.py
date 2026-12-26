"""Platform-specific timing and revision tests. These share an operator, not simulation weights."""
from pathlib import Path
import math
import sys
import time
from collections import defaultdict

import numpy as np
import torch as t
from torch import nn

from core38 import D, ROOT, SEEDS, sha, read, write, signed, save, load
import model38
from records38 import DATA, STORE, single, wave, export_csv
from timing_records38 import ridge

WORK = STORE/"response"
WORK.mkdir(exist_ok=True)
FOLDS = ("K10_chirp","K10_multisine","K1_chirp","K1_multisine","P","H")
MODES = ("project","direct","gru")
BATCH = 1024


def ak(pieces,kind):
    selected = [(k,v)for (w,k),v in pieces.items() if w==kind]
    z = []
    for k,v in selected:
        u,h,y = v["u"],v["hist"],v["y"]
        # Angle residual in rad, output angular speed in rad/s per device convention, Iq in A.
        hist = np.stack((np.deg2rad(h[:,0]-u[:,:12]),np.deg2rad(h[:,1]/14.),h[:,2]),-1)
        label = np.stack((np.deg2rad(y[:,:,0]-u[:,12:]),np.deg2rad(y[:,:,1]/14.),y[:,:,2]),-1)
        du = np.deg2rad(np.diff(u,axis=1,prepend=u[:,:1]))
        z.append((hist,du,label,np.full(len(u),k),np.zeros(len(u),int)))
    return tuple(np.concatenate(m) for m in zip(*z))


def windows(tag,kind=""):
    p = DATA/f"{tag}.npz"
    meta = read(STORE/"integrity.json")
    src = (meta["ak"]["cache"] if tag=="K" else meta["pace"][tag] if tag.startswith("P")
           else meta["arm"][tag.split("_")[1]])
    assert sha(p)==src["sha256"]
    d = load(p)
    ids = np.ones(len(d["rec"]),bool)
    if tag=="K":
        ids = (d["rec"]<3) if kind=="chirp" else (d["rec"]>=3)
    x,u,y,r = (d[k][ids] for k in ("x","u","y","rec"))
    n,axes = x.shape[:2]
    # Avoid the last-position-relative representation, even within a completed window.
    hist = np.stack((-x[...,1],x[...,0],x[...,3]),-1).reshape(-1,12,3)
    inp = np.concatenate([x[...,2],u[...,1:2]],-1).reshape(-1,13)
    target = np.stack((y[...,0],y[...,0]+u[...,0],y[...,1]+u[...,2]),-1).reshape(-1,1,3)
    return hist,inp,target,np.repeat(r,axes),np.tile(np.arange(axes),n)


def data(fold):
    if fold=="H":
        return windows("H_train"),windows("H_validation")
    if fold=="P":
        return windows("P"),windows("PX")
    target = fold.split("_")[1]
    source = next(k for k in wave.WAVES if k!=target)
    if fold.startswith("K10"):
        pieces = single()[0]
        return ak(pieces,source),ak(pieces,target)
    return windows("K",source),windows("K",target)


def fixed(fold,train,test):
    x,u,y,r,j = train
    q,v,_,_,a = test
    h = y.shape[1]
    out = {}
    # Absolute position persistence implies a moving residual in command coordinates.
    hold = np.repeat(q[:,-1:],h,1)
    hold[...,0] -= np.cumsum(v[:,12:],1)
    out["hold"] = hold
    out["target"] = np.zeros_like(hold)
    idx = np.eye(6)
    for version in ["command","complete"]:
        seq = []
        for k in range(h):
            def design(hist,cmd,axis):
                feat = [cmd[:,:13+k],idx[axis]]
                if version=="complete":
                    feat += [hist.reshape(len(hist),-1)]
                return np.column_stack(feat)
            seq.append(ridge(design(x,u,j),y[:,k],design(q,v,a),.01))
        out["ridge_"+version] = np.stack(seq,1)
    if fold.startswith("K10"):
        pieces = single()[0]
        target = fold.split("_")[1]
        source = next(k for k in wave.WAVES if k!=target)
        for mode in ("fir","qvi","delay"):
            series = []
            for rep in (1,2,3):
                target_row = pieces[target,rep]
                u0 = target_row["u"][:,12:]
                val = np.mean([wave.estimate(pieces[source,i],wave.observed(target_row),mode)[0]for i in (1,2,3)],0)
                series.append(np.stack([np.deg2rad(val[...,0]-u0),np.deg2rad(val[...,1]/14),val[...,2]],-1))
            out["p24_"+mode] = np.concatenate(series)
    return out


class Response(nn.Module):
    """One prediction path. The last real packet updates the state before autonomous generation."""
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        width = 61 if mode=="gru" else 44
        self.init = nn.Embedding(6,width)
        if mode=="gru":
            self.cell = nn.GRUCell(4,width)
            self.out = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,3))
        else:
            self.out = nn.Sequential(nn.Linear(44+4+4,96),nn.SiLU(),nn.Linear(96,88+3+12+4))

    def forward(self,hist,actions,axis,mask=0):
        n = len(hist)
        h = self.init(axis).tanh()
        z = hist.new_zeros((n,4))
        previous = hist.new_zeros((n,3))
        rows = []
        for k in range(actions.shape[1]):
            inp = t.cat((actions[:,k:k+1],previous),1)
            live = k < hist.shape[1]-mask
            if self.mode=="gru":
                h = self.cell(inp,h)
                y = previous+self.out(h)
            else:
                p,g,step,v,gate = self.out(t.cat((h,z,inp),1)).split((44,44,3,12,4),1)
                h = h+g.sigmoid()*(p.tanh()-h)
                y = previous+step
                if live:
                    v = v.tanh().reshape(n,3,4)
                    r = (hist[:,k]-y).asinh()
                    d = model38.project(v,r) if self.mode=="project" else (v*r[...,None]).sum(-2)
                    alpha = (.03+.62*gate.sigmoid())*(2.*d).tanh()
                    z = z+alpha-alpha.abs()*z
            previous = hist[:,k] if live else y
            rows.append(y)
        return t.stack(rows,1)


def normalization(train):
    x,u,y,r,j = train
    mu = x.mean((0,1))
    scale = x.std((0,1)).clip(1.e-5)
    return mu,scale,max(1.e-6,float(u.std()))


def features(ds,stats):
    mu,sd,unit = stats
    x,u,_,_,axis = ds
    return (t.as_tensor((x-mu)/sd,device="cuda",dtype=t.float32),
            t.as_tensor(u/unit,device="cuda",dtype=t.float32),
            t.as_tensor(axis,device="cuda",dtype=t.long))


def predict(net,features,stats,mask=0):
    mu,sd,_ = stats
    with t.inference_mode():
        vals = [net(*b,mask=mask)[:,12:].cpu().numpy() for b in zip(*(v.split(2048)for v in features))]
    return np.concatenate(vals)*sd+mu


def fit(fold,mode,seed,train,test):
    p = WORK/f"{fold}_{mode}_{seed}"
    updates = {"P":640,"H":1800}.get(fold,240 if fold.startswith("K10") else 400)
    version = dict(fold=fold,mode=mode,seed=seed,updates=updates,batch=BATCH,
                   code=signed(__file__,model38.__file__),inputs=sha(STORE/"integrity.json"))
    if p.with_suffix(".json").is_file():
        info = read(p.with_suffix(".json"))
        assert info["version"]==version and sha(p.with_suffix(".pt"))==info["weights"]
        assert sha(p.with_suffix(".npz"))==info["output"]
        return
    t.manual_seed(seed)
    net = Response(mode).cuda()
    opt = t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
    stats = normalization(train)
    x,u,j = features(train,stats)
    y = t.as_tensor((train[2]-stats[0])/stats[1],device="cuda",dtype=t.float32)
    tx = features(test,stats)
    idx = t.arange(BATCH,device="cuda")%len(x)
    def step():
        obs = x[idx]
        out = net(obs,u[idx],j[idx])
        err = (out[:,12:]-y[idx]).square()
        value = err[...,0].mean()+err[...,2].mean()+.25*err[...,1].mean()
        loss = value+.15*(out[:,1:12]-obs[:,1:]).square().mean()
        loss.backward()
        return loss.detach()
    # Keep the same gradient buffers over all batches. Never update during the pilot.
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):
            net.zero_grad(set_to_none=False)
            reference = step()
    t.cuda.current_stream().wait_stream(stream)
    before = t.cat([v.grad.flatten()for v in net.parameters()])
    net.zero_grad(set_to_none=False)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):
        fixed_loss = step()
    net.zero_grad(set_to_none=False)
    graph.replay()
    t.testing.assert_close(reference,fixed_loss,rtol=1.e-4,atol=1.e-5)
    after = t.cat([v.grad.flatten()for v in net.parameters()])
    relative = float((after-before).norm()/before.norm().clamp_min(1.e-8))
    assert relative<.001
    losses = []
    generator = t.Generator(device="cuda").manual_seed(seed+38034)
    for k in range(updates):
        opt.param_groups[0]["lr"] = .002*(.1+.9*math.cos(.5*math.pi*k/updates)**2)
        idx.random_(0,len(x),generator=generator)
        net.zero_grad(set_to_none=False)
        graph.replay()
        norm = t.nn.utils.clip_grad_norm_(net.parameters(),1.5,foreach=True)
        opt.step()
        losses.append(t.stack([fixed_loss,norm]))
    logs = t.stack(losses)
    assert t.isfinite(logs).all()
    net.eval()
    out = {k:predict(net,tx,stats,m)for k,m in [("live",0),("blind2",2)]}
    with t.inference_mode():
        tx0 = [v[:16].clone()for v in tx]
        old = net(*tx0,mask=2)
        tx0[0][:,-2:] = t.nan
        t.testing.assert_close(net(*tx0,mask=2),old)
        cmd = tx0[1].clone()
        cmd[:,13:] += .1
        t.testing.assert_close(net(tx0[0],cmd,tx0[2],mask=2)[:,:13],old[:,:13])
    save(p.with_suffix(".npz"),**out)
    t.save(dict(weights=net.state_dict(),mean=t.tensor(stats[0]),scale=t.tensor(stats[1]),
                input_scale=stats[2]),p.with_suffix(".pt"))
    result = dict(version=version,output=sha(p.with_suffix(".npz")),weights=sha(p.with_suffix(".pt")),
                  last_loss=float(logs[-1,0]),grad_check=relative,params=sum(v.numel()for v in net.parameters()))
    write(p.with_suffix(".json"),result)
    print(fold,mode,seed,"complete",updates,relative,flush=True)


def train_all():
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(.038)
    for fold in FOLDS:
        train,test = data(fold)
        save(WORK/("fixed_"+fold+".npz"),**fixed(fold,train,test))
        for mode in MODES:
            for seed in SEEDS:
                fit(fold,mode,seed,train,test)


def report():
    rows = []
    for fold in FOLDS:
        train,test = data(fold)
        _,_,label,rec,axis = test
        results = [(name,0,"live",val)for name,val in load(WORK/("fixed_"+fold+".npz")).items()]
        for mode in MODES:
            for seed in SEEDS:
                f = WORK/f"{fold}_{mode}_{seed}.npz"
                assert sha(f)==read(f.with_suffix(".json"))["output"]
                results.extend((mode,seed,k,v)for k,v in load(f).items())
        for method,seed,view,a in results:
            for r in np.unique(rec):
                keep = rec==r
                err = a[keep]-label[keep]
                q = err[...,0]*1.e3
                iq = err[...,2]
                rows.append(dict(fold=fold,record=int(r),method=method,seed=seed,sensors=view,
                            windows=int(keep.sum()//(6 if fold=="H" else 1)),axes=6 if fold=="H" else 1,
                            horizon=err.shape[1],angle_mrad=float(np.sqrt((q**2).mean())),
                            current_A=float(np.sqrt((iq**2).mean())),angle_mae_mrad=float(abs(q).mean()),
                            current_mae_A=float(abs(iq).mean()),last_mrad=float(np.sqrt((q[:,-1]**2).mean())),
                            peak_mae_A=float(abs(abs(a[keep,:,2]).max(1)-abs(label[keep,:,2]).max(1)).mean())))
    export_csv("response.csv",rows)
    print("records",len(rows))


if __name__=="__main__":
    if sys.argv[1]=="train":
        train_all()
    elif sys.argv[1]=="report":
        report()
    elif sys.argv[1]=="pilot":
        t.set_num_threads(1)
        t.cuda.set_per_process_memory_fraction(.035)
        for fold in ("K10_chirp","H"):
            a,b = data(fold)
            print(fold,len(a[0]),len(b[0]),flush=True)
            x,u,j = features(a,normalization(a))
            for method in MODES:
                net = Response(method).cuda()
                out = net(x[:12],u[:12],j[:12])
                out.mean().backward()
                assert t.isfinite(out).all()
                print(method,out.shape,sum(v.numel()for v in net.parameters()),flush=True)
