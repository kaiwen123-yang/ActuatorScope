"""History posterior and causal candidate-conditioned readout for the P27 experiment."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from p26_model import (World,observed,tensor,altered,plain_integrate,JointPath,loss,AXES,WIDTH,SEEDS)
from p26_core import labels
from p26_predict import fitted
from p27_features import retrieve,source

MODES=("joint","vote","no_event","no_action","uncoupled","static","secant","locked")
STEPS=1024


def array(x,d):
    pieces=[]
    for j in range(0,1024,32):
        data=source(x,d,"train",j)
        a=retrieve(x,d,"train",j)
        assert a["pilot"].shape==(256,8,7,40,3)
        z=labels(x,"train",j)
        r={k:data[k] for k in ("rx","p","extra","w","info","errors","plan","gain")}
        r.update({k:a[k] for k in ("hist","action","pilot")},y=z["y"],theta=z["theta"])
        pieces.append(r)
    return {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}


def history(a):
    h=observed({k:a[k] for k in ("p","extra","w","errors","rx","info")})
    h["probes"]=tensor(a["hist"])
    return h


def coupled_features(probe,mode):
    b=probe.clone()
    if mode in ("no_event","static"):b[...,:6]=0.
    if mode in ("uncoupled","static"):b[...,10:14]=0.;b[...,15]=0.
    if mode=="static":b.zero_()
    return b


class ActionWorld(World):
    def __init__(self,variant):
        super().__init__("guided")
        assert variant in MODES
        self.variant=variant
        self.event_embed=nn.Linear(16,WIDTH,bias=False)
        self.event_keys=nn.Linear(16,4,bias=False)
        self.request=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,24))
        self.read_keys=nn.Linear(WIDTH,24)
        self.read_values=nn.Linear(WIDTH,24)
        self.mix=nn.Sequential(nn.Linear(24+12,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.constant_(self.mix[-1].bias,1.4)

    def infer_history(self,h,locked=None):
        mode=self.variant
        probes=coupled_features(h["probes"],mode)
        prior=h["prior"]
        summary=(probes*prior[:,:,None,None]).sum(1)
        seq=self.embed(torch.cat([h["tokens"],h["evidence"].transpose(1,2)/5.],2))
        seq=self.serial(seq+self.position+self.event_embed(summary))
        keys=self.world(h["features"])
        q=keys[:,:,None,:]+self.query[None,None]
        dot=torch.einsum("bkld,btd->bklt",q,seq)/math.sqrt(WIDTH)
        dot=dot+.6*h["evidence"][:,None].clamp(max=8.)+self.event_keys(probes).transpose(-1,-2)
        change=probes[...,6:10].transpose(-1,-2)
        if mode not in ("no_event","static"):
            l=probes
            fires=torch.stack([l[...,0]+l[...,2]+l[...,3],l[...,1]+l[...,2]+l[...,4]],-2)
            dot=dot+torch.cat([l[...,5].unsqueeze(-2).expand(-1,-1,2,-1),fires],-2)
        if mode not in ("uncoupled","static"):
            # Where two changes have parallel effects, discount their separate evidence.
            cos=probes[...,12:14].transpose(-1,-2).repeat_interleave(2,-2).clamp(-1,1)
            change=change*(1.-cos.square()).clamp_min(0.).sqrt()
        dot=dot+.5*change
        context=torch.einsum("bklt,btd->bkld",dot.softmax(-1),seq)
        mod=h["confidence"][:,None,:].expand(-1,8,-1)
        if mode not in ("no_event","static"):
            # Hard zero for an unexcited upper limit. A nonzero local response can also
            # make a near-switch mechanism informative through finite perturbations.
            support=((fires.sum(-1)>0)|(change[:,:,2:].sum(-1)>1e-5)).float()
            mod=torch.cat([mod[:,:,:2],mod[:,:,2:]*support],2)
        features=torch.cat([keys,(context*mod[...,None]).mean(2),mod],2)
        output=self.output(features)
        prob=(prior.log()+1.8*output[:,:,0].tanh()).softmax(1)
        if mode=="locked":
            assert locked is not None
            prob=locked
        p=h["p"][:,:,10:13]
        step=output[:,4:,1:].tanh().double()*mod[:,4:,1:].double()
        if mode=="vote":step=0.*step
        f=p[:,:,0]
        if mode not in ("uncoupled","static"):
            # Move the first moment instead of f. Protect the endpoint at f=1.
            lag_step=.16*step[:,:,0]
            df=((1./f+lag_step).clamp(1.,6.25).reciprocal()-f).clamp(-.07,.07)
            dv=.09*step[:,:,1]
            # log(ramp duration) = const + log speed - log acceleration.
            da=(dv*mod[:,4:,3].double()-.055*step[:,:,2]).clamp(-.055,.055)
        else:
            df=.07*step[:,:,0];dv=.09*step[:,:,1];da=.055*step[:,:,2]
        z=torch.stack([(f+df).clamp(.16,1.),(p[:,:,1].log()+dv).clamp(math.log(2.5),math.log(1.e4)),
                       (p[:,:,2].log()+da).clamp(math.log(500.),math.log(1.e8))],2)
        return prob,z,seq,summary

    def readout(self,seq,summary,act):
        mode=self.variant
        n,arms,t,dim=act.shape
        if mode=="static":return torch.ones_like(act[...,0])
        # No mixing along the time axis or across candidates.
        a=act.clone()
        if mode=="no_event":a[...,6:10]=0.
        if mode=="uncoupled":a[...,4:6]=0.
        if mode=="no_action":a.zero_()
        a=a.reshape(n,arms*t,dim)
        logits=self.request(a)@self.read_keys(seq).transpose(1,2)/math.sqrt(24.)
        # Pair the six sensitivities (four coordinates and two joint directions)
        # with the history blocks exhibiting the same kind of excitability.
        logits=logits+.12*(a[:,:,:6].clamp(max=5)@summary[:,:,6:12].clamp(max=5).transpose(1,2))
        ctx=logits.softmax(-1)@self.read_values(seq)
        return self.mix(torch.cat([ctx,a],-1)).sigmoid().reshape(n,arms,t)

    def forward(self,h,actions,locked=None):
        w,z,seq,summary=self.infer_history(h,locked)
        return w,z,self.readout(seq,summary,actions)


def mix(prior,w,gate,base,changed):
    # Both arms are convex averages of physically consistent paths. Effective readout
    # can be time-dependent, but the historical posterior and states stay fixed.
    nominal=(base*prior[:,:,None,None,None]).sum(1)
    estimate=(changed*w[:,:,None,None,None]).sum(1)
    return nominal+gate[...,None]*(estimate-nominal)


class Finite(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,root,a,col):
        params=a["extra"]
        current=z.detach().numpy()
        def simulate(k):
            return tensor(plain_integrate(root,a,altered(params,k),stride=5))
        out=simulate(current)
        eps=[.006,.012,.012][col]
        high=current.copy();low=current.copy()
        high[...,col]=np.minimum(high[...,col]+eps,[1.,math.log(1e4),math.log(1e8)][col])
        low[...,col]=np.maximum(low[...,col]-eps,[.16,math.log(2.5),math.log(500.)][col])
        gap=tensor(high[...,col]-low[...,col])
        assert gap.min()>0.
        sec=(simulate(high)-simulate(low))/gap[:,:,None,None,None]
        ctx.save_for_backward(sec);ctx.col=col
        return out

    @staticmethod
    def backward(ctx,g):
        (sec,)=ctx.saved_tensors
        v=torch.zeros((*sec.shape[:2],3),dtype=torch.float64)
        v[:,:,ctx.col]=3.*(g*sec).sum((2,3,4)).double()
        return v,None,None,None


def clipped(g):
    return g*((2./len(g))/g.norm(dim=-1,keepdim=True).clamp_min(1.e-15)).clamp(max=1.)


def forward(root,a,model,j,teacher=None):
    h=history(a)
    frozen=None
    if teacher is not None:
        with torch.no_grad():frozen=teacher(h)[0]
    w,z,gate=model(h,tensor(a["action"]),frozen)
    if z.requires_grad:z.register_hook(clipped)
    base=tensor(a["pilot"])
    if model.variant=="vote":changed=base
    else:
        q=Finite.apply(z,root,a,j%3) if model.variant=="secant" else JointPath.apply(z,root,a)
        changed=torch.cat([base[:,:4],q],1)
    y=mix(frozen if frozen is not None else h["prior"],w,gate,base,changed)
    pars=tensor(np.concatenate([a["p"],a["extra"]],axis=1)[:,:,AXES])
    pars[:,4:,1:]=torch.cat([z[:,:,:1],z[:,:,1:].exp()],2).float()
    return (y,w,pars,z),gate


def teacher(root,variant,seed):
    return fitted(root,"longvote",seed).eval().requires_grad_(False) if variant=="locked" else None
