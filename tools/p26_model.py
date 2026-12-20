"""Coupled neural updates with a causal physical tangent, on CPU. P26."""
from pathlib import Path
import json,math
import numpy as np
import torch
from torch import nn
from p19_bench import digest
from p26_core import library,branch,profiles,read,labels,CODE
from p25_prepare import reconstruct,integrate
import p21_cache as pc

SEEDS=(5101,5102,5103)
MODES=("guided","plain","gru","vote","absolute")
AXES=[7,10,11,12]
HERE=Path(__file__).resolve().parent
WIDTH=48
STEPS=256


def batch(root,split,j):
    a,meta=read(root,split,j)
    path=root/"bank"/f"{split}_{j:04d}.npz"
    rec=json.loads(path.with_suffix(".json").read_text())
    assert rec==dict(setup=dict(code=CODE,source=meta["sha"],start=j,split=split),sha=digest(path))
    with np.load(path,allow_pickle=False) as z:
        a.update(extra=z["extra"],errors=z["errors"])
    return a


def plain_integrate(root,a,p,hist=None,stride=1):
    # Original simulator, also used for comparisons independent of the tangent implementation.
    n=len(p)
    assert p.shape==(n,4,16)
    lib=pc.native(root)
    x,_=reconstruct(lib,a["rx"],p if hist is None else hist)
    tr,_,q=integrate(lib,x.reshape(-1,19),p.reshape(-1,16),a["plan"].repeat(4,0),a["gain"].repeat(4,0))
    tr=tr[:,:,::stride]
    q=q[:,:,::stride]
    gap=p[...,6].reshape(-1,1,1)
    d=tr[...,0]-tr[...,2]
    e=np.where(gap>0,np.tanh(d/gap.clip(1e-15)),1.)
    tau=160.*(d-gap*e)+.28*e*e*(tr[...,5]-tr[...,8])
    return np.stack([q,tr[...,1],tau],axis=-1).reshape(n,4,7,200//stride,3).astype("f")


def tensor(x):return torch.as_tensor(x,dtype=torch.float32)


def observed(a):
    # No plans, references or labels can be supplied to the posterior here.
    p=np.concatenate([a["p"],a["extra"]],1)
    w=a["w"]
    residual=np.log1p(a["errors"])
    r=residual[:,4:,0]
    raw=np.exp(-3.*(r-r.min(1,keepdims=True)))
    gate=raw/raw.sum(1,keepdims=True)
    prior=np.column_stack([.8*w,.2*gate])
    numeric=p[:,:,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]].copy()
    numeric[...,11:13]=np.log(numeric[...,11:13])
    numeric=(numeric-np.array([28,.65,85,2.8,.006,215,.001,2.5,1,1.5,.55,4,10,0,.03,1]))/np.array(
        [12,.27,35,1.2,.003,110,.001,1.5,1,1.5,.45,4,7,.3,.03,.4])
    y=np.concatenate([numeric,residual,(residual-residual.min(1,keepdims=True)),
                      np.log(prior.clip(1e-10))[...,None]/3.],axis=2)
    rx=a["rx"]
    valid=rx[:,:,4]==0
    u=rx[:,:,0]
    v=np.stack([u/.3,np.diff(u,axis=1,prepend=u[:,:1])/.2,
        np.where(valid,rx[:,:,1]/.3,0.),np.where(valid,(u-rx[:,:,1])/.2,0.),
        np.where(valid,rx[:,:,2]/20.,0.),np.where(valid,rx[:,:,5]/4.,0.),valid],2)
    energy=a["info"][:,2:6]
    strength=np.log1p(energy.mean(-1))
    strength=strength/(1.+strength)
    time=np.log1p(energy)
    return dict(tokens=tensor(v.reshape(len(u),24,70)),evidence=tensor(time),
                confidence=tensor(strength),features=tensor(y),prior=tensor(prior),
                p=torch.from_numpy(a["extra"].copy()))


class World(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.embed=nn.Linear(74,WIDTH)
        self.position=nn.Parameter(torch.randn(1,24,WIDTH)*.03)
        self.serial=nn.GRU(WIDTH,WIDTH,batch_first=True) if mode=="gru" else nn.TransformerEncoderLayer(
                   WIDTH,4,96,0.,activation="gelu",batch_first=True,norm_first=True)
        self.query=nn.Parameter(torch.randn(4,WIDTH)*.12)
        self.world=nn.Sequential(nn.Linear(27,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
        self.output=nn.Sequential(nn.Linear(2*WIDTH+4,48),nn.SiLU(),nn.Linear(48,4))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,a):
        info=a["evidence"]
        conf=a["confidence"]
        seq=self.embed(torch.cat([a["tokens"],info.transpose(1,2)/5.],2))+self.position
        if self.mode=="gru": seq=self.serial(seq)[0]
        else: seq=self.serial(seq)
        keys=self.world(a["features"])
        q=keys[:,:,None,:]+self.query[None,None]
        dot=torch.einsum("bkld,btd->bklt",q,seq)/math.sqrt(WIDTH)
        if self.mode not in ("plain","gru"):
            dot=dot+.6*info[:,None].clamp(max=8.)
        pooled=torch.einsum("bklt,btd->bkld",dot.softmax(-1),seq)
        conf=conf[:,None].expand(-1,8,-1)
        mod=conf if self.mode not in ("plain","gru") else torch.ones_like(conf)
        hidden=torch.cat([keys,(pooled*mod[...,None]).mean(2),conf],2)
        val=self.output(hidden)
        prob=(a["prior"].log()+1.8*val[:,:,0].tanh()).softmax(1)
        # Continuous coordinates are filter, log vmax, log amax. Retain the incumbent worlds unchanged.
        d=val[:,4:,1:].tanh()*mod[:,4:,1:]*val.new_tensor([.07,.09,.055])
        if self.mode=="vote":d=0.*d
        p=a["p"][:,:,10:13]
        z=torch.cat([p[:,:,:1],p[:,:,1:].log()],-1)+d.double()
        lo=z.new_tensor([.16,math.log(2.5),math.log(500.)])
        hi=z.new_tensor([1.,math.log(1e4),math.log(1e8)])
        return prob,z.maximum(lo).minimum(hi)


def altered(params,z):
    v=params.copy()
    v[...,10]=z[...,0]
    v[...,11:13]=np.exp(z[...,1:])
    return v


class JointPath(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,root,a):
        p=altered(a["extra"],z.detach().numpy())
        q,d,_,_=branch(root,a["rx"][:,:,0],p,a["plan"],a["gain"],step=5)
        ctx.save_for_backward(tensor(d))
        return tensor(q)

    @staticmethod
    def backward(ctx,g):
        (d,)=ctx.saved_tensors
        return (g.unsqueeze(-1)*d).sum((2,3,4)).double(),None,None


def physical(root,a,obs,model):
    w,z=model(obs)
    if model.mode=="vote" and "fixed" in a: forecast=tensor(a["fixed"])
    else: forecast=JointPath.apply(z,root,a)
    all_y=torch.cat([tensor(a["base"]),forecast],1)
    y=(w[:,:,None,None,None]*all_y).sum(1)
    pars=torch.cat([tensor(a["p"][:,:,AXES]),tensor(a["extra"][:,:,AXES])],1)
    pars[:,4:,1:]=torch.cat([z[:,:,:1],z[:,:,1:].exp()],2).float()
    return y,w,pars,z


def loss(a,pred,mode):
    y,w,p,z=pred
    truth=tensor(a["y"])
    e=(y-truth)/y.new_tensor([.02,.8,.45])
    def rms(v):return (v.square().mean((1,2))+1.e-8).sqrt()
    ab=rms(e)
    dc=rms(e[:,1:]-e[:,:1])
    trajectory=(2.*dc[:,0]+.2*dc[:,1]+.2*dc[:,2]) if mode!="absolute" else 0.
    full=.55*ab[:,0]+.22*ab[:,1]+.22*ab[:,2]
    # Categorical delay likelihood, joint distances. Never read target parameters at inference.
    theta=tensor(a["theta"][:,2:])
    likelihood=(w*(p[...,0]==theta[:,None,0])).sum(1)
    ed=p[...,1:]-theta[:,None,1:]
    err=torch.cat([ed[:,:,:1]/.45,
           (p[...,2:].log()-theta[:,None,2:].log())/w.new_tensor([4.,6.])],2)
    parameter=(w*(err.abs().mean(2))).sum(1)-.3*likelihood.clamp_min(1.e-8).log()
    return (trajectory+full+.12*parameter).mean()


def train_arrays(root,source):
    # Pre-existing L2 physical forecasts can be reused after p26_data's row checks.
    rows=[]
    for j in range(0,1024,32):
        a=batch(root,"train",j)
        truth=labels(root,"train",j)
        a.update(y=truth["y"],theta=truth["theta"])
        bases=[]
        for b in range(8):
            path=source/"cache"/f"train_{j:04d}_{b}.npz"
            assert json.loads(path.with_suffix(".json").read_text())["sha"]==digest(path)
            with np.load(path,allow_pickle=False) as f:bases.append(f["world"][1::4])
        a["base"]=np.concatenate(bases)
        if j==0:
            replay=plain_integrate(root,a,a["p"],stride=5)
            np.testing.assert_allclose(replay,a["base"],atol=1.e-6,rtol=1.e-5)
        rows.append(a)
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}


def slice_data(a,ids): return {k:v[ids] for k,v in a.items()}
