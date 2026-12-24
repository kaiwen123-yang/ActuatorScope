"""Teacher side only. Each pair shares a device and an exogenous stream."""
import torch as t
from torch.nn import functional as F


def trajectory(a):
    return (a.square().mean((-1,-2))+1e-5).sqrt()


def effects(y):
    return 80.*(y[:,1:,:,3]-y[:,:1,:,3])


def cost(y):
    # mrad / A / N m (RMS of the tracking angle is taken about the common zero).
    q,s,i=y[...,3]*80.,y[...,4]*1.5,y[...,5]*1.7
    rms=lambda a:(a.square().mean(-1)+1.e-9).sqrt()
    return t.stack([rms(q),i.abs().amax(-1),rms(i),s.abs().amax(-1),rms(s)],-1)


def consequences(c):
    diff=c[:,1:]-c[:,:1]
    return t.cat([-diff[...,:1],diff[...,1:]],-1)


def score(model,out,one,gold):
    prior,y,worlds,mass=out
    d=effects(y)-effects(gold)
    effect=trajectory(d).mean()
    cross=trajectory(d[1::2]-d[::2]).mean()
    absolute=80.*(y[...,3]-gold[...,3]).abs().mean()
    sensor=(prior-one).abs().mean()
    all_channels=(y-gold).abs().mean()
    power=((y-gold)[...,4:6]*(.4+gold[...,4:6].abs())).abs().mean()
    actual=cost(gold)
    # Evaluate each trajectory before averaging costs.
    expected=(cost(worlds.transpose(2,3))*mass[:,None,:,None]).sum(2)
    scale=model.units
    predicted=consequences(expected)/scale
    target=consequences(actual)/scale
    gain=F.smooth_l1_loss(predicted[...,0],target[...,0],beta=.12)
    burdens=F.smooth_l1_loss(predicted[...,1:],target[...,1:],beta=.12)
    power_peak=(target[...,1:]-predicted[...,1:]).relu().mean()
    # No heuristic classification reward for an increasingly tiny breach probability.
    decision=gain+.55*burdens+.4*power_peak
    if model.mode=='nocost':
        decision=decision*0.
    if model.mode=='unpaired':
        cross=cross*0.
    loss=effect+.48*cross+.31*absolute+1.7*all_channels+1.4*sensor+.40*power+.8*decision
    return loss,t.stack([z.detach() for z in (loss,effect,cross,absolute,sensor,power,decision)])
