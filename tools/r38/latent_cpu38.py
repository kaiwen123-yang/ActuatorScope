"""Streaming CPU implementation of the two previously selected N policies. No real motor I/O."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import fcntl
import hashlib
import subprocess as sp
from types import SimpleNamespace

import numpy as np
import torch as t
from torch import nn

from core38 import D,SRC,sha,read,signed
from latent_data38 import N
import actuator37 as api
from stream38 import Grey
from base37 import SCALE
import latent_observer38 as ob
import latent_risk_fit38 as fit
import latent_planner38 as decision
import direction38 as search
from firmware38 import X
import laws37

RATE={1:("mean",.15,1.e-7),4:("complete",.08,.01)}
CTRL=X/"monitor"


def source():
    a=(SRC/"latent38.cu").read_text().split('extern "C" int advance_latent')[0]
    a=a.replace("#include <cuda_runtime.h>","").replace("__device__","").replace("__global__","")
    a=a.replace("dynamics(int n,", "dynamics(int threads,int n,")
    old="const int index=blockIdx.x*blockDim.x+threadIdx.x;"
    assert a.count(old)==1
    a=a.replace(old,"#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static)\n"
                 "for(int index=0;index<n*k*W;index++){")
    a=a.replace("if(traj>=n*k*W)return;","")
    assert "#pragma omp" in a and "threadIdx" not in a
    return a+"""
}
extern "C" void cpu_actuator(int jobs,int k,int h,
  const float *z,const float *last,const float *cmd,const float *packet,
  const float *target,const float *law,float *out){
  dynamics<false,true>(jobs,1,k,6,h,z,last,cmd,packet,target,law,out,nullptr,nullptr);
}
"""


@lru_cache(None)
def library():
    cpp=source()
    lib=X/"tmp"/("motor_"+hashlib.sha256(cpp.encode()).hexdigest()[:20]+".so")
    with (X/"tmp/cpu.lock").open("a")as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(".part")
            sp.run(["g++","-std=c++17","-O3","-fPIC","-ffp-contract=off","-fopenmp","-shared",
                    "-x","c++","-","-o",str(tmp)],input=cpp,text=True,check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).cpu_actuator
    f.restype=None
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    return f


def profiles():
    return {str(k):("mean_features_15" if k==1 else "reconsider_08") for k in RATE}


def weights():
    t.set_num_threads(1)
    api.clocks()
    api.base.library()
    library()
    assert read(fit.ROOT/"selected.json")["picked"]==profiles()
    heads={}
    for key,v in read(fit.ROOT/"fitted.json")["models"].items():
        f=fit.ROOT/(key+".pt")
        assert sha(f)==v["sha"]
        net=fit.Detector(key.startswith("mean"))
        net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
        heads[key]=net.eval()
    return {s:ob.fetch("belief",s,"cpu") for s in (6101,6102,6103)},heads


class Capture(Grey):
    def __init__(self):
        super().__init__()
        self.e=np.zeros(24,"f")

    def update(self,state,info,taps):
        self.e=info[0].numpy()[:,[16,4,11]].reshape(-1).copy()
        return super().update(state,info,taps)


def tomat(x):
    return t.from_numpy(np.ascontiguousarray(x,dtype="f"))


class Online:
    @t.inference_mode()
    def __init__(self,net,commands,measured,cal,threads):
        assert 1<=threads<=6 and commands.shape==(48,) and measured.shape==(48,3)
        self.net=net
        self.dev=api.Actuator(Capture(),commands,measured,cal,threads)
        self.c=np.concatenate([2*cal["normalized"][0]-1,np.log1p(cal["residual"][0]),
                               np.log1p(np.asarray(cal["score"]).reshape(1))]).astype("f")
        assert self.c.shape==(18,)
        self.prev=np.asarray([commands[-1]],"f")
        self.packet=np.asarray(measured[-1],"f")
        self.hidden=None
        self.state=None
        self.threads=threads

    def read_one(self,cmd,y):
        self.dev.predict(float(cmd))
        prior=self.dev.pending[0]/SCALE
        self.dev.consume(y)
        u=np.array([self.prev[0],cmd],"f")/.08
        r=np.array([self.packet,y],"f")/SCALE[:3]
        a,b=r[1],r[0]
        local=np.concatenate((u[1:],a,np.diff(u),a-b,np.array([u[1]-a[0],u[0]-a[0],
                 (a[0]-b[0]-np.float32(.375)*(a[1]+b[1]))*np.float32(15.),
                 (a[2]-b[2])*np.float32(3.)],"f")))
        extra=np.arcsinh(20.*(a[None]-prior[:,:3])).flatten()
        m=self.dev.tick
        phase=np.array([m>=8,(m%8)/8.],"f")
        features=np.concatenate([local,self.c,prior.ravel(),extra,self.dev.net.e,phase])
        assert features.shape==(128,)
        self.prev[0]=cmd
        self.packet=np.array(y,"f",copy=True)
        return np.clip(features,-20.,20.).astype("float16")

    @t.inference_mode()
    def absorb(self,command,packet):
        x=t.from_numpy(self.read_one(command,packet)).reshape(1,1,-1)
        y=tomat(self.packet).view(1,1,3)
        logits,worlds,context,hidden=self.net.read(x,y,1,self.hidden)
        self.hidden=hidden
        self.state=(logits[:,0].softmax(-1),worlds[:,0].contiguous(),context[:,0])
        return self.state

    @t.inference_mode()
    def warm(self,commands,packets):
        assert self.hidden is None and len(commands)==len(packets)
        x=np.stack([self.read_one(u,y)for u,y in zip(commands,packets,strict=True)])
        v=self.net.read(t.from_numpy(x)[None],tomat(packets)[None],len(x))
        self.hidden=v[3]
        self.state=(v[0][:,0].softmax(-1),v[1][:,0].contiguous(),v[2][:,0])
        return x

    @t.inference_mode()
    def preview(self,ref,choices):
        x=self.state[1]
        n,k,h=choices.shape
        assert n==1 and x.shape==(1,6,24) and ref.shape==(1,h)
        out=t.empty((1,k,6,h,11),dtype=t.float32)
        args=[x,t.from_numpy(self.prev),choices.contiguous(),tomat(self.packet),ref.contiguous(),
              params(k),out]
        assert all(z.is_cpu and z.is_contiguous() and z.dtype==t.float32 for z in args)
        library()(self.threads,k,h,*[z.data_ptr()for z in args])
        return out

    @t.inference_mode()
    def solve(self,target,incumbent,lag,heads,detail=False):
        kind,threshold,limit=RATE[lag]
        h=len(target)
        ref,before=tomat(target)[None],tomat(incumbent)[None]
        basis=search.basis(h,lag,before)
        first=search.first(before,basis,lag)
        prefix=self.preview(ref,first)
        p=self.state[0]
        more=search.second("mean_dir",prefix,p,ref,before,basis,lag)
        suffix=self.preview(ref,more)
        path=t.cat([prefix,suffix],1)
        plans=t.cat([first,more],1)
        costs=decision.old.summary(path,ref)
        gain=costs[:,:1,:,0]-costs[...,0]
        sample=costs[...,1:]-costs[:,:1,:,1:]
        grid,w=decision.Snapshot.grid(SimpleNamespace(name="belief"),path,p)
        g=(gain*p[:,None]).sum(2)
        b=t.maximum((sample*p[:,None,:,None]).sum(2),(grid*w[:,None,:,None]).sum(2))
        feat=representation(self.state,plans,gain,sample,grid,path,before,ref,lag,kind)
        alarms=t.stack([heads[kind+"_"+stage](feat) for stage in ("ordinary","future")]).sigmoid()
        risk=alarms.amax((0,3))
        ok=(b<=limit).all(-1)&(g>.01)&(risk<=threshold)
        merit=t.where(ok,g,-t.inf)
        merit[:,0]=0.
        index=int(merit[0].argmax())
        choice=plans[0,index].numpy().copy()
        if detail:
            return choice,index,(g,b,risk,feat,plans,path)
        return choice,index


@lru_cache(None)
def params(n):
    return laws37.config((laws37.CONTINUE,)*n,"cpu")


def representation(state,plans,gain,sample,grid,path,incumbent,ref,lag,kind):
    # Same scaling, ordering and masking as the recorded classifiers. No future sensor input.
    p,z,_=state
    n,k,h=plans.shape
    effect=t.cat((gain[...,None],sample*10.,grid*10.),-1)
    mean=(effect*p[:,None,:,None]).sum(2)
    head=t.cat((mean,plans.new_full((n,k,1),h/20.)),2)
    if kind=="mean":
        return t.cat([head,head.new_zeros((n,k,61))],2)
    centered=effect-mean[:,:,None]
    spread=(centered.square()*p[:,None,:,None]).sum(2).clamp_min(0.).sqrt()
    fraction=((effect>0).float()*p[:,None,:,None]).sum(2)
    danger=effect.clone()
    danger[...,0]*=-1.
    peak=t.where(p[:,None,:,None]>.01,danger,-t.inf).amax(2)
    err=path[...,4]-ref[:,None,None]
    raw=plans-incumbent[:,None]
    u=path[...,0]
    du=u-u[:,:1]
    costs=t.stack([1000.*err.square().mean(-1).sqrt(),abs(path[...,6]).amax(-1),
                 abs(path[...,5]).amax(-1),path[...,7].amax(-1),path[...,9].amax(-1)],-1)
    baseline=(costs[:,0]*p[...,None]).sum(1)
    mu=lambda y:(y*p).sum(1)
    sd=lambda y:mu((y-mu(y)[:,None]).square()).sqrt()
    j,x=z[...,8],z[...,23]
    ctx=t.stack([p.max(1).values,-mu(p.clamp_min(1.e-12).log()),mu(100*j),sd(100*j),
        mu(10*x),sd(10*x),mu(10*abs(x)),mu(z[...,14])/10.,sd(z[...,14])/10.,
        mu(z[...,15])/6.,sd(z[...,15])/6.,mu(abs(z[...,3])),mu(z[...,6]),mu(z[...,7]),
        mu(z[...,9])*.01,mu(z[...,10])*100.],1)
    mu_world=lambda y:(y*p[:,None]).sum(2)
    motion=t.stack([abs(raw).amax(-1),raw.mean(-1),raw.square().mean(-1).sqrt(),
             raw[:,:,lag],raw[:,:,-1],abs(plans).amax(-1),mu_world(du.abs().amax(-1)),
             mu_world(du.mean(-1)),mu_world(du[:,:,:,lag]),mu_world(du.square().mean(-1).sqrt()),
             mu_world(abs(u).amax(-1)),mu_world((abs(u)>.149).float().mean(-1)),
             plans.new_full((n,k),lag/4.)],-1)
    return t.cat([head,spread,fraction,peak,t.cat([baseline,ctx],1)[:,None].expand(-1,k,-1),motion],2)


def construct(net,v,row,threads,warm=111):
    u=v["cmd"][row]
    packet=v["packet"][row]
    cal={k[4:]:x[row:row+1] for k,x in v.items() if k.startswith("fit_")}
    live=Online(net,u[:48],packet[:48],cal,threads)
    x=live.warm(u[48:48+warm],packet[48:48+warm])
    return live,x
