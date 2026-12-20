"""Drive identification from the past only. Joint and factorized classifiers use the same tokens."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from p19_bench import digest,store_json
from p26_model import batch,labels,observed,SEEDS
from p26_train import configure

LEVELS=([1.,2.,3.,4.],[.22,.45,1.],[5.,12.,1.e4],[1250.,5000.,1.e8])
NAMES=("separate","joint")
STEPS=1024


def key(theta):
    out=[]
    for j,k in enumerate(LEVELS):
        t=torch.as_tensor(k,dtype=theta.dtype)
        a=theta[...,j,None]
        if j>=2:a,t=a.log(),t.log()
        out.append(torch.argmin((a-t).abs(),-1))
    return torch.stack(out,-1)


def flat(idx):
    return ((idx[...,0]*3+idx[...,1])*3+idx[...,2])*3+idx[...,3]


def features(a):
    h=observed(a)
    r=a["rx"]
    u=r[:,:,0]
    mask=r[:,:,4]==0
    q=r[:,:,1]
    i=r[:,:,5]
    def diff(x):
        return np.diff(x,axis=1,prepend=x[:,:1])
    # Hold values are constructed from previously available packets only. The mask is explicit.
    data=np.stack([u/.3,q/.3,(u-q)/.2,i/4.,mask,diff(u)/.05,diff(q)/.005,
                   diff(i)/.3,diff(diff(u))/.05,diff(diff(i))/.3],1)
    summary=torch.cat([h["features"].mean(1),h["features"].std(1),
                       h["confidence"],h["evidence"].amax(2)/5.],1)
    return torch.tensor(data,dtype=torch.float32).clamp(-12,12),summary


class Identifier(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.body=nn.Sequential(nn.Conv1d(10,32,7,padding=3),nn.GroupNorm(4,32),nn.SiLU(),
                    nn.Conv1d(32,40,7,stride=2,padding=3),nn.GroupNorm(4,40),nn.SiLU(),
                    nn.Conv1d(40,48,9,stride=2,padding=4),nn.GroupNorm(6,48),nn.SiLU(),
                    nn.Conv1d(48,48,7,stride=2,padding=3),nn.GroupNorm(6,48),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(48*6+62,128),nn.SiLU(),nn.Linear(128,108 if name=="joint" else 13))

    def forward(self,x,context):
        z=self.body(x)
        token=torch.cat([F.adaptive_avg_pool1d(z,3),F.adaptive_max_pool1d(z,3)],2)
        logits=self.head(torch.cat([token.flatten(1),context],1))
        if self.name=="joint":
            lp=logits.log_softmax(-1).reshape(-1,4,3,3,3)
        else:
            u,v,w,a=[t.log_softmax(-1) for t in logits.split([4,3,3,3],1)]
            lp=(u[:,:,None,None,None]+v[:,None,:,None,None]+w[:,None,None,:,None]+a[:,None,None,None,:])
        marg=[torch.logsumexp(lp,tuple(j for j in range(1,5) if j!=k)) for k in range(1,5)]
        return lp.flatten(1),marg


def fit(root,name,seed,x,c,theta):
    configure(seed)
    net=Identifier(name)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    target=key(theta)
    ids=torch.Generator().manual_seed(seed+26)
    path=root/"private"/"id"/f"{name}_{seed}"
    path.mkdir(exist_ok=True,parents=True)
    start=0;curve=[]
    inputs=hashlib.sha256("".join(digest(root/"train"/f"batch_{j:04}.json") for j in range(0,1024,32)).encode()).hexdigest()
    cfg=dict(kind=name,seed=seed,steps=STEPS,train=19122001,code=digest(Path(__file__)),inputs=inputs)
    if (path/"resume.pt").exists():
        ck=torch.load(path/"resume.pt",map_location="cpu",weights_only=True)
        assert ck["cfg"]==cfg
        net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"])
        ids.set_state(ck["rng"]);start=ck["step"];curve=ck["curve"]
    for j in range(start,STEPS):
        ix=torch.randint(len(x),(64,),generator=ids)
        logp,marg=net(x[ix],c[ix])
        y=target[ix]
        # The same two objectives are used for both models, even if factorization makes them equivalent.
        value=.5*F.nll_loss(logp,flat(y))+.5*sum(F.nll_loss(m,y[:,i]) for i,m in enumerate(marg))
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%128==0:
            curve.append([j+1,value.item()])
            torch.save(dict(cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),curve=curve,
                            rng=ids.get_state(),step=j+1),path/"work.tmp")
            (path/"work.tmp").replace(path/"resume.pt")
            print(name,seed,j+1,round(value.item(),4),flush=True)
    torch.save(net.state_dict(),path/"final.pt")
    store_json(path/"done.json",dict(cfg=cfg,sha=digest(path/"final.pt"),trace=curve,
                                    params=sum(p.numel() for p in net.parameters())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--worker",type=int,required=True,choices=range(6))
    a=p.parse_args()
    configure(SEEDS[0])
    parts=[]
    for s in range(0,1024,32):
        h=batch(a.root,"train",s)
        x,c=features(h)
        theta=labels(a.root,"train",s)["theta"]
        parts.append((x,c,torch.tensor(theta[:,2:],dtype=torch.float32)))
    fit(a.root,NAMES[a.worker//3],SEEDS[a.worker%3],*(torch.cat(col) for col in zip(*parts)))
