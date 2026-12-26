"""Fit a local action-error predictor on nprice folds only. No calibration or final labels."""
import sys
import json
import time
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from core38 import D,SRC,SEEDS,load,read,write,sha,signed
from latent_risk_features38 import FIT,ROOT,CORE,WIDTH,signature
from latent_train38 import save_torch
from after38 import wait_stage

HEADS=("ordinary","future")
ARCH=("mean","complete")
EPOCHS=20
BATCH=1024


class Detector(nn.Module):
    def __init__(self,mean=False):
        super().__init__()
        self.register_buffer("center",t.zeros(WIDTH))
        self.register_buffer("unit",t.ones(WIDTH))
        mask=t.ones(WIDTH)
        if mean:
            mask[CORE:]=0.
        self.register_buffer("mask",mask)
        self.net=nn.Sequential(nn.Linear(WIDTH,80),nn.SiLU(),nn.Linear(80,80),nn.SiLU(),nn.Linear(80,2))

    def forward(self,x):
        z=((x-self.center)/self.unit).clamp(-8.,8.)*self.mask
        return self.net(z)


def data(tag,info):
    assert tag in FIT
    rows=[]
    for seed in SEEDS:
        for lag in (4,1):
            key=f"{tag}_{seed}_{lag}"
            check=info["files"][key]
            a=ROOT/("source_"+key+".npz")
            b=ROOT/("target_"+key+".npz")
            assert check["source"]==sha(a) and check["truth"]==sha(b)
            x,y=load(a,"feature")["feature"],load(b)["labels"]
            assert x.shape==(check["histories"],4,17,WIDTH) and y.shape==(*x.shape[:3],2)
            assert not y[:,:,0,0].any()
            rows.append((x[:,:,1:].reshape(-1,WIDTH),y[:,:,1:].reshape(-1,2)))
    features,labels=(t.tensor(np.concatenate(a),dtype=t.float32,device="cuda")for a in zip(*rows))
    assert len(features)==len(labels)==262144
    return features,labels


def train(x,y,kind,seed):
    t.manual_seed(seed)
    net=Detector(kind=="mean").cuda()
    net.center.copy_(x.mean(0))
    net.unit.copy_(x.std(0).clamp_min(1.e-4))
    rng=np.random.default_rng(seed)
    curve=[]
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02,fused=True)
    for e in range(EPOCHS):
        opt.param_groups[0]["lr"]=.0002+.0009*(1.+np.cos(np.pi*e/EPOCHS))
        order=t.from_numpy(rng.permutation(len(x))).cuda()
        losses=[]
        for idx in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            pred=net(x.index_select(0,idx))
            loss=F.binary_cross_entropy_with_logits(pred,y.index_select(0,idx))
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),3.,foreach=True)
            opt.step()
            losses.append(loss.detach())
        avg=t.stack(losses)
        assert t.isfinite(avg).all()
        curve.append(float(avg.mean()))
    return net.eval(),curve


def fit():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.04)
    r=read(ROOT/"fit_data.json")
    assert r["version"]==signature()
    meta=dict(data=sha(ROOT/"fit_data.json"),code=sha(__file__),epochs=EPOCHS,batch=BATCH,models={})
    for j,tag in enumerate(FIT):
        x,y=data(tag,r)
        for kind in ARCH:
            name=kind+"_"+HEADS[j]
            seed=3802460+j
            net,curve=train(x,y,kind,seed)
            f=ROOT/(name+".pt")
            save_torch(f,net.state_dict())
            meta["models"][name]=dict(seed=seed,rows=len(x),initial=curve[0],last=curve[-1],curve=curve,
                parameters=sum(v.numel() for v in net.parameters()),positive=y.mean(0).tolist(),sha=sha(f))
            print(name,len(x),curve[0],curve[-1],flush=True)
    write(ROOT/"fitted.json",meta)


def fetch():
    info=read(ROOT/"fitted.json")
    assert info["data"]==sha(ROOT/"fit_data.json") and info["code"]==sha(__file__)
    models={}
    for key,r in info["models"].items():
        p=ROOT/(key+".pt")
        assert sha(p)==r["sha"]
        net=Detector(key.startswith("mean"))
        net.load_state_dict(t.load(p,map_location="cpu",weights_only=True))
        models[key]=net.eval().cuda()
    assert len(models)==4
    return models


if __name__=="__main__":
    if sys.argv[1:]==["after"]:
        wait_stage("riskfeatures")
    fit()
