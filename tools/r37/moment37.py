"""Causal, local moments of a 20-ms electromechanical residual.
A frozen observer provides the *initial* state. Every hypothetical input owns a copy.
"""
import torch as t
from torch import nn

from base37 import SCALE
import motor37 as base

VERSIONS=('moment','constant','direct','nolabel','uncoupled')
SHARED=128
LOCAL=64
DT=.02


def polynomial(coeff,s):
    """Value, integral, twice the integral weighted by (s-x), for x from 0 to s."""
    a,b,c=coeff.unbind(-1)
    q=s*s
    value=a+b*(2*s-1)+c*(6*q-6*s+1)
    integral=s*(a+b*(s-1)+c*(2*q-3*s+1))
    weighted=q*(a+b*(2*s/3-1)+c*(s-1)*(s-1))
    return value,integral,weighted


def increments(raw,inertia,variant):
    """Both actuator sides share the same transmitted force, except the direct baseline.
    Return normalized corrections to a,v,q,w,packet i,end i,shaft,mean shaft,hidden i.
    """
    x=raw.tanh()
    if variant=='direct':
        a,v,q,w,packet,current,tau,average,di,second=x.unbind(-1)
        return (.28*a,.55*v,.19*q,.48*w,.45*packet,.45*current,.34*tau,
                     .20*average,.31*di+.09*second)
    current,tau,drag,age=x.split((3,3,3,1),-1)
    if variant=='constant':
        current,tau,drag=(t.cat((z[...,:1],z[...,1:]*0.),-1)for z in (current,tau,drag))
    current,tau,drag=.28*current,.17*tau,.23*drag
    at=.85+.15*age[...,0]
    motor=.6*current-tau
    load=tau-drag
    _,im,pm=polynomial(motor,at)
    _,il,pl=polynomial(load,1.)
    packet=polynomial(current,at)[0]
    end,current_mean,_=polynomial(current,1.)
    shaft,average,_=polynomial(tau,1.)
    return (DT*DT*pm/(2*.00145*.08),DT*im/(.00145*3.),
            DT*DT*pl/(2*inertia*.08),DT*il/(inertia*3.),
            packet/1.7,end/1.7,shaft/1.5,average/1.5,current_mean/1.7)


class Moment(nn.Module):
    separate=True

    def __init__(self,port,variant):
        super().__init__()
        assert variant in VERSIONS
        self.variant=variant
        self.mode='unpaired' if variant=='uncoupled' else 'moment'
        self.port=port.eval().requires_grad_(False)
        d=base.LOCAL+base.FAST+8+2
        self.start=base.mlp(port.width+8*d+18,384,SHARED+8*LOCAL)
        self.step=nn.Sequential(nn.Linear(SHARED+LOCAL+d+13,224),nn.SiLU(),
                      nn.Linear(224,144),nn.SiLU(),nn.Linear(144,2*LOCAL+10))
        with t.no_grad():
            self.step[-1].weight[-10:]*=.001
            self.step[-1].bias[-10:].zero_()

    @property
    def units(self):
        return self.port.units

    def phase(self,state):
        _,s,h,e,w,j,_=state
        return t.cat((s,h,e,.2*w[...,None],(j*80.-1.)[...,None]),-1)

    def init(self,state):
        g,s,h,e,w,j,c=state
        x=self.start(t.cat((g,self.phase(state).flatten(1),c),1)).float().tanh()
        shared,local=x.split((SHARED,8*LOCAL),-1)
        extra=t.cat((shared[:,None].expand(-1,8,-1),local.view(len(c),8,LOCAL)),-1)
        return extra,s,h,e,w,j,c

    def read(self,*args):
        return self.init(self.port.read(*args))

    def forecast_weights(self,state):
        return self.port.forecast_weights(state)

    def transition(self,state,cmd,ref):
        # A branch never reads a different branch's future packet or control.
        nxt,y=self.port.advance_worlds(state,cmd,ref)
        g,s,h,e,w,j,c=nxt
        features=t.cat((g,self.phase(state),cmd.expand(-1,8)[...,None],ref,y),-1)
        prior,gate,coeff=self.step(features).float().split((LOCAL,LOCAL,10),-1)
        slow,fast=g.split((SHARED,LOCAL),-1)
        fast=fast+(prior.tanh()-fast)*gate.sigmoid()
        a,v,q,d,ip,ie,shaft,avg,di=increments(coeff,j,self.variant)
        e=t.cat((e[...,:5]+t.stack([a,v,q,d,di],-1),e[...,5:]),-1)
        measured=y+t.stack((a,v,ip,q,shaft,ie),-1)
        # Effective endpoint load velocity and interval-average transmission,
        # expressed here as increments with respect to the grey-box quadrature.
        diagnostic=t.stack([e[...,3],y[...,4]-ref[...,4]+avg],-1)
        return (t.cat((slow,fast),-1),s,h,e,w,j,c),measured,diagnostic

    def advance_worlds(self,state,cmd,ref):
        nxt,y,_=self.transition(state,cmd,ref)
        return nxt,y

    def simulate(self,state,plans):
        n,k,h,_=plans.shape
        roll=base.copies(state,k)
        cmd,physical=base.standardize(plans.flatten(0,1))
        ys=[];stats=[]
        for j in range(h):
            roll,y,m=self.transition(roll,cmd[:,j],physical[:,j])
            ys.append(y)
            stats.append(m)
        return tuple(t.stack(values,1).unflatten(0,(n,k))for values in (ys,stats))

    def roll_open(self,state,plans):
        worlds,_=self.simulate(state,plans)
        return (worlds*self.forecast_weights(state)[:,None,None,:,None]).sum(3)

    def forward(self,prior,plans):
        state=self.init(prior)
        w=self.forecast_weights(state)
        y,d=self.simulate(state,plans)
        return (y*w[:,None,None,:,None]).sum(3),y,w,d
