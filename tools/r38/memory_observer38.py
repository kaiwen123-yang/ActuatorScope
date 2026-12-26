"""Revise a persistent six-hypothesis physical state with signed evidence from completed blocks."""
import numpy as np
import torch as t
from torch import nn
from core38 import SEEDS,SRC,signed,read,sha
import program_observer38 as base
import memory_physics38 as hist
from memory_physics38 import M,S
import program_data38 as data

METHODS=("memory","direct","reset","anchor","nodiff","neural")
REVISE=("memory","direct","reset","nodiff")
GROUPS=("load","gear","dry","drive","external")
AXES=((8,),(9,10,11,17,18),(12,13,16,19,22),(14,15,20,21,24,25,26,27,28,29,30),(23,))
FAST=(0,0,1,1,0,0,2,3)
SCALES=(.002,.12,.08)
BREAK=4


def version():
    return {**hist.signature(),**signed(__file__,base.__file__,base.prior.__file__,data.__file__)}


def weight(method):
    assert method in METHODS
    return method if method in ("neural","nodiff")else "drive"


def init(method,seed,device="cuda"):
    t.manual_seed(seed)
    net=Observer(method)
    origin=base.fetch(weight(method),seed,"cpu")
    assert set(origin.state_dict())<=set(net.state_dict())
    patch=net.load_state_dict(origin.state_dict(),strict=False)
    assert all(k.startswith(("embed.","gate."))for k in patch.missing_keys)and not patch.unexpected_keys
    return net.to(device)


def fetch(method,seed,device="cuda"):
    f=M/"models"/f"{method}_{seed}.pt"
    r=read(f.with_suffix(".json"))
    assert method in METHODS and seed in SEEDS
    assert r["model"]==sha(f) and r["recipe"]["mechanics"]==version()
    m=Observer(method)
    m.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return m.to(device).eval()


def absorb_nuisance(matrix):
    # Eliminate each of the last three coefficients of a ridge-regularized local fit.
    # First six columns are 5 physical contrasts and the measured residual.
    assert matrix.shape[-2:]==(12,9)
    h=matrix.transpose(-1,-2)@matrix
    for _ in range(3):
        z=h[...,:-1,-1:]
        h=h[...,:-1,:-1]-z*z.transpose(-2,-1)/(1.+h[...,-1:,-1:])
    return h


def propose(net,x,y):
    assert y.size(1)%4==0 and y.size(1)>=52
    logits,states,h,_=net.read(x,y,4)
    logp=logits[:,11:].log_softmax(2)
    state=states[:,11:]
    context=h[:,11:]
    raw=net.drive(context).float()
    driver=net.center0+net.span0*raw[...,:6].tanh()
    active=raw[...,6:].sigmoid()
    theta=t.cat([net.device0[:6]+active*(driver-net.device0[:6]),active],-1)
    z=t.cat([state,theta[:,:,None].expand(-1,-1,6,-1)],-1)
    return z,logp,context


class Observer(base.Joint):
    def __init__(self,kind):
        assert kind in METHODS
        super().__init__("neural"if kind=="neural"else "worlds")
        self.method=kind
        if kind in REVISE:
            self.embed=nn.Sequential(nn.Linear(256,32),nn.SiLU())
            self.gate=nn.Sequential(nn.Linear(103,128),nn.LayerNorm(128),nn.SiLU(),
                       nn.Linear(128,96),nn.SiLU(),nn.Linear(96,11))
            # Warm start near the current proposal. None of the updates has a hard ceiling.
            with t.no_grad():
                self.gate[-1].weight.mul_(.1)
                self.gate[-1].bias.copy_(t.tensor([1.45,1.45,1.45,1.45,1.45,2.2,1.6,1.45,1.45,.95,0.]))
            mask=t.zeros(9,31)
            extra=t.zeros_like(mask)
            for i,idx in enumerate(AXES,1):
                mask[i,list(idx)]=1.
            assert (mask[:,8:].sum(0)==1.).all()
            extra[6,2]=.003
            extra[7,3]=.32
            extra[8,6:8]=.20
            values=dict(swap=mask,delta=extra,noise_scale=t.tensor(SCALES),fast_id=t.tensor(FAST),
                       slow_id=mask[1:6,8:].argmax(0),upper=t.triu_indices(5,5))
            for k,v in values.items():
                self.register_buffer(k,v,persistent=False)

    def collapse(self,p,z,h,program,mode="main"):
        if self.method=="neural"or mode=="average":
            z=(p[...,None]*z).sum(1,keepdim=True)
            p=t.ones_like(p[:,:1])
        states=t.cat([z,program[:,None].expand(-1,z.size(1),-1)],-1)
        return p,states,h

    @t.no_grad()
    def evidence(self,old,proposal,prev,cmd,y,runner=hist.forward):
        # The baseline prediction depends solely on the last carried state and issued commands.
        n,w=old.shape[:2]
        assert w==6 and cmd.shape==(n,4) and y.shape==(n,4,3)
        a=old[:,:,None]
        trials=a+self.swap[None,None]*(proposal-old)[:,:,None]+self.delta[None,None]
        out=runner(trials.reshape(n,w*9,31),prev,cmd).reshape(n,w,9,4,11)
        center=out[:,:,0,:,:3]
        r=(y[:,None]-center)/self.noise_scale
        end=out[:,:,0,-1,3:]
        responses=(out[:,:,1:,:,:3]-center[:,:,None])/self.noise_scale
        q=t.cat([responses[:,:,:5],r[:,:,None],responses[:,:,5:]],2)
        gram=absorb_nuisance(q.flatten(3).transpose(-2,-1))
        G=gram[...,:5,:5]
        b=gram[...,:5,5]
        credit=2.*b-G.diagonal(dim1=-2,dim2=-1)
        picked=G[...,self.upper[0],self.upper[1]]
        summary=t.cat([picked,b,credit,gram[...,5,5:]],-1)
        if self.method=="direct":
            summary=t.zeros_like(summary)
        return r.flatten(2),summary,end

    def revise(self,z,logp,new,lp,h,previous,command,received,runner=hist.forward,flow=hist.end):
        r,summary,end=self.evidence(z,new,previous,command,received,runner)
        here=t.cat([end,z[...,8:]],-1)
        scale=t.cat([self.units,self.device_units])
        diff=(new-here)/scale
        features=t.cat([self.embed(h)[:,None].expand(-1,6,-1),
           diff.asinh(),r.asinh(),(.1*summary).asinh(),.2*logp[...,None],.2*lp[...,None]],-1)
        assert features.size(-1)==103
        raw=self.gate(features).float()
        alpha=raw[...,:5].sigmoid()
        beta=raw[...,5:9].sigmoid()
        inheritance=(-raw[...,9]).sigmoid()
        posterior=(lp+inheritance*(logp-lp)+2.*raw[...,10].tanh()).log_softmax(-1)
        common=(posterior.exp()*alpha[...,3]).sum(1,keepdim=True)
        alpha=t.cat([alpha[...,:3],common[:,:,None].expand(-1,6,1),alpha[...,4:]],-1)
        rate=alpha.index_select(2,self.slow_id)
        slow=z[...,8:]+rate*(new[...,8:]-z[...,8:])
        propagated=flow(t.cat([z[...,:8],slow],-1),previous,command)
        fast=propagated+beta.index_select(2,self.fast_id)*(new[...,:8]-propagated)
        return t.cat([fast,slow],-1),posterior,alpha,beta,summary[...,20:25]

    def observe(self,inputs,y,supervised=False,trace=None):
        x,u=inputs
        if self.method not in REVISE:
            return super().observe(x,y,supervised)
        props,prob,h=propose(self,x,y)
        z,logp=props[:,0],prob[:,0]
        estimates=[]
        mass=[]
        for j in range(1,props.size(1)):
            start=44+4*j
            if self.method=="reset":
                z,logp=props[:,j-1],prob[:,j-1]
            elif self.training and j>1 and (j-1)%BREAK==0:
                z,logp=z.detach(),logp.detach()
            z,logp,a,b,credit=self.revise(z,logp,props[:,j],prob[:,j],h[:,j],u[:,start-1],
                                    u[:,start:start+4],y[:,start:start+4])
            if trace is not None:
                trace.append((z,logp,a,b,credit))
            if supervised or j==props.size(1)-1:
                estimates.append(z)
                mass.append(logp)
        z=t.stack(estimates,1)
        logp=t.stack(mass,1)
        driver=z[:,:,0,24:]
        context=h[:,1:]if supervised else h[:,-1:]
        assert logp.size(1)==context.size(1)
        return logp,z[...,:24],context,driver,t.logit(driver[...,6],eps=1.e-6)

    def choice(self,inputs,y,mode="main"):
        logits,z,h,theta,_=self.observe(inputs,y)
        p=logits[:,0].softmax(-1)
        return self.collapse(p,z[:,0],h[:,0],theta[:,0],mode),p,theta[:,0]
