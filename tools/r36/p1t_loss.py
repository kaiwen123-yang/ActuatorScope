"""P1T paired learning. Only this file receives simulator outcomes and intervention indicators."""
import torch as t
import torch.nn.functional as F
import p1s_loss as earlier
from p1t_net import same_until

def effect(y):
    return 80.*(y[...,1:,:,3]-y[...,:1,:,3])
def norm(z):
    return (z.square().mean((-1,-2))+.0001).sqrt()
def contact(r,pred,gold,plans):
    origin=gold[...,:1,:,4:6].abs().amax(-2,keepdim=True)
    present=same_until(plans)[...,None]
    gaps=gold[...,4:6].abs()-origin
    violation=t.stack((gaps[...,0]*1.5>1e-7,gaps[...,1]*1.7>1e-7),-1).float()
    logit=r[...,12:].unflatten(-1,(10,2))
    bce=F.binary_cross_entropy_with_logits(logit,violation,reduction='none')
    count=present.sum().clamp(min=1.)
    warn=(bce*present*(1.+1.5*violation)).sum()/(2*count)
    # Action-specific contact waveform and time of a missed maximum.
    raw=gold[...,4:6];estimated=pred[...,4:6]
    near=raw.abs()/(raw.abs().amax(-2,keepdim=True)+.0001)
    timing=((.4+near.square())*(raw-estimated).abs()*present).sum()/(2*count)
    missed=(raw.abs()-estimated.abs()).relu()
    under=(missed*near.pow(5)*present).sum()/(2*count)
    return warn+1.4*timing+2.2*under

def objective(m,out,f,truth,one,cause):
    obs,pred,r,flags,_,_=out
    error=pred-truth
    contrast=effect(error)
    original=norm(contrast[...,:3,:])
    base=norm(effect(f[...,1:7]-truth)[...,:3,:])
    wrong=(original-base).relu().mean()
    double=contrast[1::2]-contrast[::2]
    ref=effect(truth)
    amount=norm((ref[1::2]-ref[::2])[...,:3,:])
    importance=(1.9/(amount+.19)).sqrt().clamp(.45,2.8)
    interaction=(importance*(norm(double[...,:3,:])+.15*norm(double[...,3:,:]))).mean()
    identification=(F.binary_cross_entropy_with_logits(flags,cause,reduction='none')*(1.+3.*cause)).mean()
    history=(obs-one).abs().mean()
    # C uses all matched arms. Its input may be detached; the motion loss remains active.
    decision=earlier.risk_loss(r[...,:12],truth,f,m.action.core.unit)
    pulse=contact(r,pred.detach()if m.mode=='noc'else pred,truth,f)
    absolute=80.*error[...,3].abs().mean()
    value=(original.mean()+.30*norm(contrast[...,3:,:]).mean()+.31*absolute+1.2*error.abs().mean()+
           1.5*history+.16*wrong+(.0 if m.mode=='unpaired'else .43)*interaction+
           (.0 if m.mode=='nolabel'else .26)*identification+.64*decision+(.0 if m.mode=='nopeak'else .28)*pulse)
    terms=(value,original.mean(),absolute,interaction,history,identification,decision,pulse,wrong)
    return value,t.stack([v.detach()for v in terms])
