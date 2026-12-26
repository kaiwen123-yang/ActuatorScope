"""Select a common drive correction from past causal forecasts. No teacher fields are accepted."""
import ctypes as ct
import subprocess as sp
import fcntl,os
import hashlib
from functools import lru_cache
import sys,time
import numpy as np
import torch as t
from scipy.stats import qmc
from core38 import SRC,sha,signed,write,read,load,save,checked
from adapt_data38 import B
from latent_predict38 import tensor,setup
import latent_observer38 as ob
import latent_mechanics38 as dyn
import laws37

ANCHORS=tuple(range(56,145,8))
MODES=("nominal","timing","fit","guard","guard_zero")
PARAMS=("position","velocity","electric","back_emf","pole_ratio","deadband","softness","tx_shift","rx_shift")
CENTER=np.array([22,.17,800.,12.,1.,0.,0.,0.,0.],"f")
LOW=np.array([12,.075,420.,5.,.65,0.,0.,-3.,-2.],"f")
HIGH=np.array([32,.305,1100.,19.,1.35,.06,1.,3.,2.],"f")
SCALAR=np.array([.003,.15,.08],"f")
NTIME=15


def options():
    # No hidden firmware setting is used as a template.
    delays=[(a,b)for a in (-4,-2,0,2,4)for b in (-2,0,2)if a or b]
    clocks=np.tile(CENTER,(len(delays),1))
    clocks[:,-2:]=delays
    coarse=qmc.Sobol(d=9,scramble=True,seed=3803380).random_base2(m=7)
    singles=np.tile(CENTER,(14,1))
    for i in range(7):
        singles[2*i,i]=(CENTER[i]+HIGH[i])*.5
        singles[2*i+1,i]=(CENTER[i]+LOW[i])*.5 if CENTER[i]!=LOW[i] else HIGH[i]
    choices=np.vstack((CENTER,clocks,singles,LOW+(HIGH-LOW)*coarse)).astype("f")
    assert choices.shape==(157,9) and len(np.unique(choices,axis=0))==157
    return choices


def code():
    # Reuse the same reduced mechanics, grid, temporal integration and sensor quantizer.
    src=(SRC/"latent38.cu").read_text()
    def replace(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    replace("D j,k,b,c,f,l,tx,rx,eta,asym,hard,dragforce,pole,limit,drag,external;",
            "D j,k,b,c,f,l,tx,rx,eta,asym,hard,dragforce,pole,limit,drag,external;"
            "float kp,kd,speed,emf,ratio,band,soft;")
    replace("D r=clip((22.f*(x.r-x.a)-.17f*x.v)/.60f,0.f-limit,limit);","""
        D demand=(kp*(x.r-x.a)-kd*x.v)/.60f;
        demand=demand-clip(demand,-band,band);
        D r=clip(demand,0.f-limit,limit);
        r=r+soft*(limit*tanhf(demand.v/limit.v)-r);
    """)
    replace("800.f*(r-x.i)-12.f*x.v,pole*(u-x.r)", "speed*(r-x.i)-emf*x.v,ratio*pole*(u-x.r)")
    replace("__global__ void dynamics(int n,int k,int W,int h,",
            "__global__ void dynamics(int n,int k,int W,int h,int candidates,const float *delta,")
    replace("X x={P(0)","const float *theta=delta+(arm*candidates+(candidates>1?plan:0))*9; X x={P(0)")
    replace("P(20),P(21),P(22),P(23)};", """P(20),P(21),P(22),P(23),
             theta[0],theta[1],theta[2],theta[3],theta[4],theta[5],theta[6]};
    m.tx=clip(m.tx+theta[7],0.f,19.f);m.rx=clip(m.rx+theta[8],0.f,9.f);""")
    replace("int advance_latent(int n,int k,int w,int h,int mode,",
            "int adapt(int n,int k,int w,int h,int mode,int candidates,const float *delta,")
    replace(">(n,k,w,h,z,prev,cmd,y,target,law,out,adj,d)",">(n,k,w,h,candidates,delta,z,prev,cmd,y,target,law,out,adj,d)")
    replace("if(mode==2){ RUN(true,false); }","if(mode==2)return -1;")
    return src


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    source=code()
    name=hashlib.sha256((source+arch).encode()).hexdigest()[:20]
    so=B/"tmp"/("solve_"+name+".so")
    with (B/"tmp/nv.lock").open("a")as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix(".part")
            cu=so.with_suffix(".cu")
            cu.write_text(source)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(cu),"-o",str(tmp)],check=True)
            tmp.replace(so)
    f=ct.CDLL(str(so)).adapt
    f.argtypes=[ct.c_int]*6+[ct.c_void_p]*11
    f.restype=ct.c_int
    return f


@t.inference_mode()
def apply(z,prev,action,knob,packet=None,ref=None,law=None):
    n,k,h=action.shape
    assert z.shape==(n,6,24) and prev.shape==(n,)
    if knob.ndim==2:
        knob=knob[:,None]
    assert knob.size(1)in (1,k) and knob.shape==(n,knob.size(1),9)
    assert n*k*6*h*11<2**30
    mode=int(packet is not None)
    assert (mode==0 and ref is law is None)or(mode==1 and packet.shape==(n,3) and ref.shape==(n,h) and law.shape==(k,5))
    result=z.new_empty(n,k,6,h,11,dtype=t.float32)
    args=[v.float().contiguous() if v is not None else None for v in
          (knob,z,prev,action,packet,ref,law,result,None,None)]
    assert all(x is None or x.is_cuda and x.device.index==t.cuda.current_device() for x in args)
    rc=kernel()(n,k,6,h,mode,args[0].shape[1],
        *[x.data_ptr()if x is not None else None for x in args],t.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(rc)
    return result


def signals(v):
    ref={k:v[k]for k in ("context","coast","rx","evidence")}
    return t.from_numpy(ob.signals(v["cmd"],v["packet"],ref)).cuda()


def describe(net,v):
    assert v["cmd"].shape[1]==160 and set(v).isdisjoint({"z","teacher","noise","truth","past","x"})
    ref=tensor(v["packet"][:,48:])
    logits,z,_,_=net.read(signals(v),ref,1)
    return logits.softmax(-1),z


@t.inference_mode()
def select(net,v):
    p,z=describe(net,v)
    idx=t.tensor(ANCHORS,dtype=t.long,device=p.device)
    u,y=tensor(v["cmd"]),tensor(v["packet"])
    n,k=len(p),len(ANCHORS)
    # The cohort assignment and future test suffix never enter either half of selection.
    proposal=tensor(options())
    ticks=idx[:,None]+t.arange(6,device=p.device)
    seq=u[:,ticks].reshape(n*k,1,6)
    prev=u[:,idx-1].reshape(-1)
    packets=y[:,ticks]
    latent=z[:,idx-49].reshape(n*k,6,24)
    probability=p[:,idx-49].reshape(n*k,6)
    matrix=[]
    for part in proposal.split(24):
        choices=part[None].expand(n*k,-1,-1)
        result=apply(latent,prev,seq.expand(-1,len(part),-1),choices)
        average=(result[...,1:4]*probability[:,None,:,None,None]).sum(2)
        d=(average.reshape(n,k,len(part),6,3)-packets[:,:,None])/tensor(SCALAR)
        penalty=(d.square()+1.).sqrt()-1.
        matrix.append(penalty.mean(3))
    scores=t.cat(matrix,2)
    assert scores.shape==(n,12,157,3) and t.isfinite(scores).all()
    train=scores[:,:9].mean(1)
    check=scores[:,9:].mean(1)
    best=train.mean(-1).argmin(1)
    clock=train[:,:NTIME].mean(-1).argmin(1)
    rows=t.arange(n,device=p.device)
    after=check[rows,best]
    original=check[:,0]
    use=(after.mean(1)<=.95*original.mean(1)) & (after<=1.10*original).all(1)
    selected=t.where(use,best,0)
    return dict(timing=clock,fit=best,guard=selected,accepted=use.int(),
             validation_before=original,validation_after=after,calibration_before=train[:,0],calibration_after=train[rows,best])


def legal(tag,n):
    b=checked(tag,fields=("cmd","packet","ref","plans"))
    a=checked(tag,"physics",("context","coast","rx","evidence"))
    return {k:v[:n].copy()for k,v in dict(b,**a).items()}


@t.inference_mode()
def pilot():
    setup()
    net=ob.fetch("belief",6101)
    checks=[]
    for tag in ("pilot","pilot_shift"):
        b=legal(tag,24)
        u,r=tensor(b["cmd"][:,-1]),tensor(b["packet"][:,-1])
        actions=tensor(b["plans"])
        p,z=describe(net,b)
        x=z[:,-1].contiguous()
        standard=tensor(options()[:1]).expand(len(x),-1)
        a=dyn.launch(x,u,actions)
        y=apply(x,u,actions,standard)
        t.testing.assert_close(y,a,atol=0.,rtol=0.)
        goal=tensor(b["ref"][:,:20])
        add=goal.new_zeros((len(x),3,20))
        config=laws37.config(laws37.HELD[:3],"cuda")
        first=dyn.feedback(x,u,add,r,goal,config)
        second=apply(x,u,add,standard,r,goal,config)
        t.testing.assert_close(first,second,atol=0.,rtol=0.)
        selected=select(net,b)
        other={k:v.copy() for k,v in b.items()}
        for k in ("cmd","packet","rx","coast"):
            other[k][:,-10:]*=-.5
        # Keep scaled historical inputs at the identical values expected by the visible adapter.
        other["ref"]*=-1.
        other["plans"]*=-1.
        alt=select(net,other)
        for k in selected:
            t.testing.assert_close(selected[k],alt[k],rtol=0.,atol=0.)
            if tag=="pilot_shift":
                t.testing.assert_close(selected[k][::2],selected[k][1::2],rtol=0.,atol=0.)
        checks.append(dict(tag=tag,rows=len(x),unchanged=True,selected=int((selected["guard"]>0).sum())))
    write(B/"tables/calibration_pilot.json",dict(program=sha(__file__),checks=checks,
          bank_size=len(options()),order=PARAMS,hash=hashlib.sha256(options().tobytes()).hexdigest()))
    print(checks)


if __name__=="__main__":
    pilot()
