"""One physical state stream on CPU. No network, hardware driver, or teacher state."""
from base39 import *
import ctypes as ct
import fcntl
from functools import lru_cache
import subprocess as sp
import time
import torch as t
import online39 as shared
from online39 import core,search,laws
from base37 import SCALE
import memory_physics38 as hist
import program_mechanics38 as physical

ROOT=OUT/"clock"
ROOT.mkdir(exist_ok=True)
THREADS=2


def sources():
    return {**hist.signature(),**signed(__file__,shared.__file__,core.__file__,search.__file__,
                                       laws.__file__,core.prev.__file__,core.prev.base.__file__)}


def code(history):
    s=hist.code()if history else physical.code()
    s=s.split('extern "C" int')[0]
    s=s.replace("#include <cuda_runtime.h>","").replace("__device__","").replace("__global__","")
    s=s.replace("dynamics(int n,", "dynamics(int threads,int n,")
    head="const int index=blockIdx.x*blockDim.x+threadIdx.x;"
    assert s.count(head)==1
    s=s.replace(head,"#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static)\n"
                     "for(int index=0;index<n*k*W;index++){")
    s=s.replace("if(traj>=n*k*W)return;","")
    assert "#pragma omp" in s and "threadIdx"not in s
    mode="false"if history else "true"
    return s+"""
}
extern "C" void run_cpu(int nt,int k,int w,int length,const float *z,const float *last,
        const float *actions,const float *packet,const float *goal,const float *law,float *out) {
    dynamics<false,"""+mode+""">(nt,1,k,w,length,z,last,actions,packet,goal,law,out,nullptr,nullptr);
}
"""


@lru_cache(None)
def library(history):
    src=code(history)
    file=ROOT/("dynamics_"+hashlib.sha256(src.encode()).hexdigest()[:20]+".so")
    with (ROOT/"build.lock").open("a")as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not file.is_file():
            tmp=file.with_suffix(".part")
            sp.run(["g++","-O3","-ffp-contract=off","-fPIC","-fopenmp","-std=c++17","-x",
                    "c++","-shared","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(file)
    fn=ct.CDLL(str(file)).run_cpu
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
    fn.restype=None
    return fn


def setup():
    t.set_num_threads(1)
    library(True)
    library(False)


def run(z,last,plans,y=None,goal=None,num=THREADS):
    history=y is None
    n,k,h=plans.shape
    w=z.size(1)
    assert n==1 and z.shape==(1,w,31) and last.shape==(1,)
    assert 0<h<=50 and 0<w<=64 and 0<k<=17
    if history:
        assert k==1
        coeff=None
    else:
        assert y.shape==(1,3)and goal.shape==(1,h)
        coeff=laws.config((laws.CONTINUE,)*k,"cpu")
    output=t.empty((n,k,w,h,11),dtype=t.float32)
    args=[x.float().contiguous()if x is not None else None for x in (z,last,plans,y,goal,coeff,output)]
    assert all(x is None or x.device.type=="cpu"for x in args)
    library(history)(num,k,w,h,*[a.data_ptr()if a is not None else None for a in args])
    return output


def history(z,last,cmd):
    return run(z,last,cmd[:,None],num=1)[:,0]


def end(z,last,cmd):
    return history(z,last,cmd)[:,:,-1,3:]


def tensor(a):
    return t.from_numpy(np.ascontiguousarray(a,dtype="f"))


class Device:
    neural=shared.Stream.neural

    def __init__(self,model):
        self.model=model
        self.name=model.variant
        assert self.name in ("joint","single","neural")
        self.count=0
        self.hidden=None
        self.carried=None
        self.ctx=None

    def block(self,feats,cmd,y):
        net=self.model
        p,z,h,self.hidden=net.read(t.from_numpy(feats),y,4,self.hidden)
        start=0 if self.count else 11
        context=h[:,start:]
        drive=net.drive(context)
        a=drive[...,6:].sigmoid()
        b=net.center0+net.span0*drive[...,:6].tanh()
        theta=t.cat((net.device0[:6]+a*(b-net.device0[:6]),a),-1)
        props=t.cat((z[:,start:],theta[:,:,None].expand(-1,-1,6,-1)),-1)
        lp=p[:,start:].log_softmax(-1)
        if self.name=="neural":
            state,weights=props[:,-1],lp[:,-1]
        else:
            for j in range(props.size(1)):
                loc=4*(j+start)
                point=props[:,j],lp[:,j]
                if self.carried is None:
                    self.carried=point
                else:
                    q=loc+int(self.count>0)
                    self.carried=net.revise(*self.carried,*point,context[:,j],cmd[:,q-1],cmd[:,q:q+4],y[:,loc:loc+4],
                                  runner=history,flow=end)[:2]
            state,weights=self.carried
        self.state=weights.softmax(1),state,context[:,-1]
        self.last=cmd[:,-1]
        self.measured=y[:,-1]
        self.count+=y.size(1)

    @t.inference_mode()
    def prime(self,v):
        assert self.count==0 and v["cmd"].shape==(1,156) and v["packet"].shape==(1,156,3)
        assert set(v)<=set(("cmd","packet","fit_score","fit_param","fit_normalized","fit_residual"))
        x=core.prev.base.features(v)
        self.ctx=x[0,-1,12:].copy()
        self.block(x,tensor(v["cmd"]),tensor(v["packet"]))

    @t.inference_mode()
    def update(self,commands,packet):
        assert commands.shape==(4,) and packet.shape==(4,3) and self.count>=156
        last=np.concatenate((self.last.numpy(),commands)).astype("f")
        y=np.concatenate((self.measured.numpy(),packet),0).astype("f")
        u=last/.08
        r=y/SCALE[:3]
        x=np.zeros((4,30),"f")
        x[:,0],x[:,1:4]=u[1:],r[1:]
        x[:,4],x[:,5:8]=np.diff(u),np.diff(r,axis=0)
        x[:,8],x[:,9]=u[1:]-r[1:,0],u[:-1]-r[1:,0]
        x[:,10]=15.*(x[:,5]-.375*(r[1:,1]+r[:-1,1]))
        x[:,11]=3.*x[:,7]
        x[:,12:]=self.ctx
        actual=x.clip(-20.,20.).astype("float16")
        self.block(actual[None],tensor(last[None]),tensor(y[None,1:]))
        return actual

    @t.inference_mode()
    def choose(self,goal,previous,rule="strict15",prune=False):
        ref=tensor(goal[None])
        before=tensor(previous[None])
        assert goal.shape==previous.shape and self.count==180-len(goal)
        assert rule in (*shared.LEARNED,"native")
        p,z,h=self.state
        central=(z*p[...,None]).sum(1,keepdim=True)
        split=self.name=="joint"and not prune
        coord=t.cat((central,z),1)if split else central
        b=search.basis(len(goal),1,before)
        a=search.first(before,b,1)
        if self.name=="neural":
            left,_,cache=self.neural(ref,a)
        else:
            left=run(coord,self.last,a,self.measured,ref)
        q=search.second("mean_dir",left[:,:,:1],p.new_ones((1,1)),ref,before,b,1)
        right=self.neural(ref,q,cache)[0]if self.name=="neural"else run(coord,self.last,q,self.measured,ref)
        plans=t.cat((a,q),1)
        path=t.cat((left,right),1)
        pressure=core.changes(core.metrics(path[:,:,0],ref))
        d=pressure[0].numpy()
        first=np.flatnonzero(shared.permission(d[None],np.zeros((1,17),"f"),rule)[0])
        physical=17*coord.size(1)if self.name!="neural"else 0
        probability=np.zeros(17,"f")
        if rule!="native"and (len(first)>1 or not prune):
            if prune and self.name=="joint":
                keep=plans.index_select(1,t.from_numpy(first))
                aux=run(z,self.last,keep,self.measured,ref)
                fill=t.zeros((1,17,6,len(goal),11),dtype=aux.dtype)
                fill[:,first]=aux
                path=t.cat((path,fill),2)
                physical+=6*len(first)
            _,logits,_=self.model.assess(self.state,path,ref,plans)
            probability=logits[0,:,0].sigmoid().numpy()
        allowed=shared.permission(d[None],probability[None],rule)[0]
        choice=int(np.where(allowed,d[:,0],-np.inf).argmax())
        return dict(action=plans[0,choice].numpy().copy(),choice=choice,allowed=allowed.copy(),risk=probability.copy(),
                    considered=first,branches=physical,delta=d.copy())
