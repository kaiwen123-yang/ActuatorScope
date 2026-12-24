"""Estimate the burden of feedback plans between packets without simulator labels.

The same previously fitted band of sensor delays is used for all proposals.
Corrections describe a low-rate discrepancy. Only the physical model resolves
inter-sample shape. No production safety or real motor control is implied.
"""
import ctypes as ct
import fcntl
import hashlib
import os
import subprocess
from functools import lru_cache
import numpy as np
import torch as t

from base37 import D,SCALE
import bank37 as bank
import mpc37 as ctrl
import feedback37 as fb

SRC=bank.chart.M.CXX+r"""
// One thread for each continuous explanation and candidate; all endpoints are
// evaluated using the same observation offset shared with the reference.
__global__ void envelope37(int n,int a,int h,int phases,int sub,const X* xs,const M* ms,
       const float *last,const float *actions,const float* delta,float *out){
 int thread=blockIdx.x*blockDim.x+threadIdx.x;
 if(thread>=n*a*8*phases)return;
 int id=thread/phases,phase=thread%phases,g=id%8,row=id/(a*8),slot=id/8;
 X x=xs[row*8+g];M m=ms[row*8+g];
 int lag=int(m.lag+.5f);
 int lo=max(0,lag-18),hi=min(6,lag-1);
 int rx=phases==1?(lo+hi)/2:min(hi,max(lo,phase));
 float dt=.001f/sub;
 float im=0.f,sm=0.f,ii=0.f,ss=0.f;
 int count=0;
 for(int tick=0;tick<20*h+rx;tick++){
    int step=tick-lag;
    float u=(step<0)?last[(row*2+(step>=-20))*8+g]:actions[(slot*h+step/20)*8+g];
    int j=(tick-rx)/20;
    int index=((slot*h+j)*8+g)*2;
    float ti=0,ct=0,tf=0,cf=0;
    if(tick>=rx){
        ti=j?delta[index-16]:0.f; ct=j?delta[index-15]:0.f;
        tf=delta[index];cf=delta[index+1];
    }
    for(int k=0;k<sub;k++){
      X b=rhs(m,x,u);
      X temp=add(x,b,.5f*dt);
      X y=add(x,rhs(m,temp,u),dt);
      if(tick>=rx){
        float r0=float(((tick-rx)%20)*sub+k)/(20*sub);
        float r1=r0+1.f/(20*sub);
        float i0=x.i+ct+(cf-ct)*r0,i1=y.i+ct+(cf-ct)*r1;
        float s0=torque(m,x)+ti+(tf-ti)*r0,s1=torque(m,y)+ti+(tf-ti)*r1;
        im=fmaxf(im,fmaxf(fabsf(i0),fabsf(i1)));
        sm=fmaxf(sm,fmaxf(fabsf(s0),fabsf(s1)));
        ii+=.5f*(i0*i0+i1*i1);
        ss+=.5f*(s0*s0+s1*s1);
        count++;
      }
      x=y;
    }
 }
 float *dest=out+thread*4;
 dest[0]=im;dest[1]=sqrtf(ii/count);dest[2]=sm;dest[3]=sqrtf(ss/count);
}
extern "C" int dense37(int n,int a,int h,int phases,int sub,const X* xs,const M* ms,
      const float *last,const float *actions,const float* delta,float *out,cudaStream_t stream){
  envelope37<<<(n*a*8*phases+127)/128,128,0,stream>>>(n,a,h,phases,sub,xs,ms,last,actions,delta,out);
  return int(cudaGetLastError());
}
"""


@lru_cache(None)
def engine():
    arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
    tag=hashlib.sha256((SRC+arch).encode()).hexdigest()[:16]
    path=D/'tmp'/('envelope_'+tag+'.so')
    with (D/'tmp'/'envelope.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            src=path.with_suffix('.cu')
            src.write_text(SRC)
            part=path.with_suffix('.part')
            subprocess.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false',
                            '-Xcompiler','-fPIC','-std=c++17','-O3','-shared',str(src),'-o',str(part)],check=True)
            part.replace(path)
    fn=ct.CDLL(str(path)).dense37
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*7
    fn.restype=ct.c_int
    return fn


def quadrature(xs,ms,delay,u,residual,phases,sub):
    n,a,h,g=u.shape
    assert g==8 and residual.shape==(*u.shape,2)
    assert xs.shape==(n,8,8) and ms.shape==(n,8,14) and delay.shape==(n,2,8)
    assert phases in (1,7) and sub in (2,4,8)
    destination=t.empty((n,a,8,phases,4),device=xs.device)
    bank.call(engine(),[n,a,h,phases,sub],[v.contiguous()for v in
              [xs,ms,delay,u,residual,destination]])
    return destination


def burdens(observer,trajectories,mass,phases=7,sub=4):
    # Under a single-output predictor use its own action sequence for all physical paths.
    cmd=trajectories[...,0].transpose(2,3).expand(-1,-1,-1,8).contiguous()
    physical,_=bank.roll(observer.xs,observer.ms,observer.delay,cmd)
    neural=trajectories[...,5:7].transpose(2,3)
    if neural.size(3)==8:
        weight=mass
        delta=neural-physical[...,4:6]
    else:
        if observer.model is None:
            weight=fb.weights(observer.name,None,observer.state)
        elif observer.name in ('equal','joint'):
            weight=observer.model.weights(observer.state)
        else:
            weight=observer.state[-1]
        assert weight.shape==(len(cmd),8)
        reference=(physical[...,4:6]*weight[:,None,None,:,None]).sum(3,keepdim=True)
        delta=(neural-reference).expand_as(physical[...,4:6])
    z=quadrature(observer.xs,observer.ms,observer.delay,cmd,delta,phases,sub)
    difference=z-z[:,:1]
    # Max over compatible source offsets of a difference, never the difference of two maxima.
    return (difference.amax(3)*weight[:,None,:,None]).sum(2)


def choose(observer,target,rule):
    """The first round and the weighted second proposal center are held exactly as in C3."""
    cmd,raw,lo,hi=before=ctrl.base_action(observer,target)
    n,h=target.shape
    index=t.arange(n,device=cmd.device)
    a=cmd.new_tensor([[0,0,0],[-.18,0,0],[.18,0,0],[-.7,.25,0],[.7,-.25,0],
                      [0.,-.35,.12],[0.,.35,-.12],[-.22,-.36,.25],[.22,.36,-.25]])[None].expand(n,-1,-1)
    y,w=observer.preview(target,ctrl.shape(before,target,a,'shape'))
    mu,_=ctrl.candidate_scores(y,w,target)
    _,rank=ctrl.choose(mu)
    center=(rank.div(.55).softmax(1)[...,None]*a).sum(1)
    perturb=cmd.new_tensor([[0.,0.,0.],[-.075,0.,0.],[.075,0.,0.],[0.,-.085,0.],
                           [0.,.085,0.],[0.,0.,-.10],[0.,0.,.10],[-.08,.055,-.025]])
    second=(center[:,None]+perturb[None]).clamp(-1.,1.)
    z,_=observer.preview(target,ctrl.shape(before,target,second,'shape'))
    paths=t.cat([y,z],1)
    mu,worst=ctrl.candidate_scores(paths,w,target)
    if rule=='sample':
        gap=mu[:,:,1:]
    else:
        gap=burdens(observer,paths,w,phases=1 if rule=='mid' else 7)
        if rule=='both':
            gap=t.maximum(gap,mu[:,:,1:])
        elif rule not in ('mid','phase'):
            raise ValueError(rule)
    score=t.cat([mu[:,:,:1],gap],-1)
    selected,_=ctrl.choose(score)
    plan=paths[index,selected]
    first=plan[:,0,0,0]
    mismatch=(plan[:,:,0,0]-first[:,None]).abs().amax(1)
    difference=(plan[...,0]-paths[:,0,...,0]).abs().amax(1)>1.e-7
    phase=t.where(difference.any(-1),difference.float().argmax(-1)+1,0)
    return t.stack([first,cmd,selected.float(),phase.float(),score[index,selected,0],
                    mu[index,selected,0],worst[index,selected,0],mismatch,
                    mu[index,selected,1:].amax(-1),gap[index,selected].amax(-1)],1)
