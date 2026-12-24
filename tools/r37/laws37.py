"""Synthetic held-out controllers. Pure functions in the deployment information set."""
from typing import NamedTuple
import numpy as np
import torch as t

from base37 import UNIT
from draw37 import SET, duplicate

DT=.020
H=50


class Law(NamedTuple):
    name: str
    p: float
    d: float
    integral: float
    current: float
    slew: float


# These four definitions are never passed to identification or control training.
HELD=(Law('P',.26,0.,0.,0.,.055),
      Law('PD',.32,.009,0.,0.,.055),
      Law('PIaw',.13,.003,1.6,0.,.055),
      Law('limited',.18,.006,.65,.0075,.033))
# Separate, development-only continuation. Not a held-out comparison.
CONTINUE=Law('dev',.15,.004,0.,0.,.047)


def references(tag,n,horizon=H):
    # Known target at the decision time. The law has no future applied commands.
    seed=SET[tag][0]
    rng=np.random.default_rng([seed,3705])
    a=(rng.uniform(.022,.072,n//2)*rng.choice([-1.,1.],n//2))[:,None]
    k=np.arange(horizon)[None,:]
    first=-a*np.minimum(1.,(k+1)/5.)
    second=first+1.55*a*np.clip((k-16)/8.,0.,1.)
    stop=second-.55*a*np.clip((k-35)/8.,0.,1.)
    return duplicate(stop).astype('f')


def config(laws,device):
    return t.tensor([law[1:] for law in laws],dtype=t.float32,device=device)


def action(packet,reference,integral,previous,params,correction=0.):
    """All arguments use SI units. Controller state is cloned with each branch."""
    p,d,ki,cur,slew=params.unbind(-1)
    angle,vel,amps=packet.unbind(-1)
    e=reference-angle
    pending=(integral+DT*ki*e).clamp(-.026,.026)
    core=reference+p*e-d*vel-cur*amps.tanh()+correction
    request=core+pending
    low=(previous-slew).clamp_min(-.15)
    high=(previous+slew).clamp_max(.15)
    u=t.maximum(low,t.minimum(high,request))
    freeze=(request-u)*e>0
    return u,t.where(freeze,integral,pending)


def quantized(y):
    units=y.new_tensor(UNIT)
    return (y/units).round()*units


def reference_action(law,obs,ref,integral,last,correction=0.):
    """Independent NumPy implementation for the scoring object."""
    e=ref-obs[...,0]
    pending=np.clip(integral+DT*law.integral*e,-.026,.026)
    r=ref+law.p*e-law.d*obs[...,1]-law.current*np.tanh(obs[...,2])+correction+pending
    sent=np.clip(np.clip(r,last-law.slew,last+law.slew),-.15,.15)
    return sent,np.where((r-sent)*e>0,integral,pending)


def check():
    rng=np.random.default_rng(3700002)
    last=rng.uniform(-.149,.149,(512,len(HELD))).astype('f')
    mem=last*0
    high=0.
    for k in range(50):
        ref=rng.uniform(-.12,.12,(len(last),1)).astype('f')
        y=rng.standard_normal((*last.shape,3)).astype('f')*[.055,2.,.6]
        y=y.astype('f')
        u,z=action(*[t.from_numpy(x)for x in (y,ref,mem,last)],config(HELD,'cpu'))
        for i,law in enumerate(HELD):
            a,b=reference_action(law,y[:,i],ref[:,0],mem[:,i],last[:,i])
            high=max(high,float(abs(u[:,i].numpy()-a).max()),float(abs(z[:,i].numpy()-b).max()))
        mem=z.numpy().copy()
        last=u.numpy().copy()
    assert high<1e-6,high
    return dict(steps=50,streams=512,laws=len(HELD),max_gap=high)
