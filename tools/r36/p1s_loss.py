"""C training uses real simulator outcomes only in this loss, hidden event labels only during training."""
import torch as t
import torch.nn.functional as F
import p1s_net as net
def action(y):return 80.*(y[...,1:,:,3]-y[...,:1,:,3])
def rms(x):return (x.square().mean((-1,-2))+.0001).sqrt()
def risk_loss(decision,y,plan,unit):
    truth=net.contrasts(y)
    truth=truth[...,1:,:];pred=decision[...,1:,:]
    normalized=truth/unit
    active=((plan[...,1:,:,0]-plan[...,:1,:,0]).abs().amax(-1)>1.e-7).float()
    gain=truth[...,0]
    violation=(truth[...,1:]>1.e-7).any(-1).float()
    useful=(gain>.01).float()*(1.-violation)
    loc=pred[...,:5];spread=pred[...,5:10]
    dist=F.smooth_l1_loss(loc,normalized,beta=.16,reduction='none').mean(-1)
    # q0.9 of adverse signed error: downside of gain, upside of burdens.
    error=normalized-loc
    side=t.cat([-error[...,:1],error[...,1:]],-1)-spread
    pin=(.90*side.relu()+.10*(-side).relu()).mean(-1)
    bce=F.binary_cross_entropy_with_logits(pred[...,10],violation,reduction='none')
    win=F.binary_cross_entropy_with_logits(pred[...,11],useful,reduction='none')
    return ((.7*dist+.65*pin+.6*bce+.55*win)*active).sum()/active.sum().clamp(min=1.)
def objective(model,obs,pred,risk,logits,plan,target,one,changes):
    delta=pred-target
    effect=action(delta)
    core=rms(effect[...,:3,:])
    original=rms(action(plan[...,1:7]-target)[...,:3,:])
    harm=(core-original).relu()
    pair=effect[1::2]-effect[::2]
    truth_action=action(target)
    scale=rms(truth_action[1::2]-truth_action[::2])
    weight=(2./(scale+.25)).sqrt().clamp(.45,2.)
    twin=(rms(pair[...,:3,:])*weight).mean()
    absolute=80.*delta[...,3].abs().mean()
    err=(obs-one).abs().mean()
    # Prior at t has observed through t-1. Never train a prior to read a change from the current label.
    tag=changes[:,:-1]
    classify=F.binary_cross_entropy_with_logits(logits[:,1:],tag,reduction='none')
    support=(classify*(1.+tag*3.)).mean()
    decision=risk_loss(risk,target,plan,model.c.unit)
    val=(core.mean()+.27*rms(effect[...,3:,:]).mean()+.30*absolute+1.2*delta.abs().mean()+
         1.35*err+.18*harm.mean()+(.0 if model.mode=='unpaired'else .31)*twin+
         (.0 if model.mode=='noaux'else .23)*support+.60*decision)
    return val,t.stack([v.detach()for v in (val,core.mean(),twin,err,support,decision,harm.mean())])
