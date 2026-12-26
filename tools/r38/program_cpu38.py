"""Single-actuator CPU observer, drive propagation and action choice for simulation. No hardware I/O."""
import ctypes as ct
import fcntl
import hashlib
from functools import lru_cache
import subprocess as sp
from types import SimpleNamespace
import numpy as np
import torch as t
from core38 import D,SRC,SEEDS,read,write,signed,sha
from program_data38 import U,S,INITIAL
import program_control38 as batch
import program_observer38 as model
import latent_cpu38 as old
from latent_cpu38 import tomat
import direction38 as search
from base37 import SCALE

p=batch.p
pred=batch.pred
fit=batch.risk
THREADS=2
ROOT=U/"cpu"
ROOT.mkdir(exist_ok=True)


def version():
    return {**batch.source(),**signed(__file__,old.__file__,old.api.__file__,old.api.base.__file__,
                                     SRC/"horizon_feedback38.py",SRC/"stream38.py")}


def code():
    src=model.physics.code().split('extern "C" int advance_program')[0]
    src=src.replace("#include <cuda_runtime.h>","").replace("__device__","").replace("__global__","")
    src=src.replace("dynamics(int n,", "dynamics(int threads,int n,")
    head="const int index=blockIdx.x*blockDim.x+threadIdx.x;"
    assert src.count(head)==1
    src=src.replace(head,"#pragma omp parallel for num_threads(threads) if(threads>1) schedule(static)\n"
                     "for(int index=0;index<n*k*W;index++){")
    src=src.replace("if(traj>=n*k*W)return;","")
    assert "#pragma omp" in src and "threadIdx" not in src
    return src+"""
}
extern "C" void cpu_drive(int jobs,int k,int w,int h,
  const float *z,const float *last,const float *cmd,const float *packet,
  const float *target,const float *law,float *out){
  dynamics<false,true>(jobs,1,k,w,h,z,last,cmd,packet,target,law,out,nullptr,nullptr);
}
"""


@lru_cache(None)
def library():
    src=code()
    f=U/"tmp"/("cpu_"+hashlib.sha256(src.encode()).hexdigest()[:20]+".so")
    with (U/"tmp/build_cpu.lock").open("a")as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not f.exists():
            tmp=f.with_suffix(".part")
            sp.run(["g++","-O3","-fPIC","-ffp-contract=off","-fopenmp","-std=c++17","-shared","-x",
                    "c++","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(f)
    fn=ct.CDLL(str(f)).cpu_drive
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
    fn.restype=None
    return fn


def setup():
    t.set_num_threads(1)
    library()
    old.api.clocks()
    old.api.base.library()
    assert read(fit.ROOT/"selected.json")["picked"]["1"]=="mean_features_15"
    heads={}
    for key,r in read(fit.ROOT/"fitted.json")["models"].items():
        if key.startswith("mean_"):
            f=fit.ROOT/(key+".pt")
            assert sha(f)==r["sha"]
            net=fit.Detector(True)
            net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
            heads[key]=net.eval()
    assert len(heads)==2 and fit.CORE==10
    return heads


def fetch(m,seed):
    b=pred.base(m)
    if m not in pred.OLD:
        return model.fetch(b,seed,"cpu")
    f=pred.tfit.stem(b,"long",seed)
    assert sha(f)==pred.checkpoint(m,seed)
    net=pred.prior.Observer(b)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.eval()


class Device:
    """A single persistent CPU history. Each packet is consumed exactly once."""
    def __init__(self,net,m):
        self.name=m
        self.model=net
        self.h=None
        self.count=0
        self.old=None

    @t.inference_mode()
    def warm(self,v,row):
        assert self.count==0
        assert not any(k in v for k in ("z","x","noise","past","program","ref","open"))
        if self.name in pred.OLD:
            self.old,x=old.construct(self.model,v,row,THREADS)
        else:
            raw=batch.subset(v,slice(row,row+1))
            raw.update(cmd=raw["cmd"][:,:159],packet=raw["packet"][:,:159])
            x=model.features(raw)[0]
            self.ctx=x[-1,12:].copy()
            assert not x[:47,12:].any()
            self.prev=np.asarray(raw["cmd"][0,-1:],"f")
            self.rx=np.asarray(raw["packet"][0,-1],"f")
            self.h=self.model.read(t.from_numpy(x[None]),tomat(raw["packet"]),159)[3]
        self.count=159
        return x

    def feature(self,u,packet):
        cmd=np.array([self.prev[0],u],"f")/.08
        b,a=np.array([self.rx,packet],"f")/SCALE[:3]
        x=np.empty(30,"f")
        x[:4]=cmd[1],*a
        x[4:8]=cmd[1]-cmd[0],*(a-b)
        x[8]=cmd[1]-a[0]
        x[9]=cmd[0]-a[0]
        x[10]=np.float32(15.)*(x[5]-np.float32(.375)*(a[1]+b[1]))
        x[11]=np.float32(3.)*x[7]
        x[12:]=self.ctx
        return x.clip(-20.,20.).astype("float16")

    @t.inference_mode()
    def absorb(self,cmd,packet):
        assert self.count>=159
        self.count+=1
        if self.old is not None:
            p0,z,h=self.old.absorb(cmd,packet)
            if self.name=="T_point":
                p0,z=self.model.mixture(p0,z)
                z=t.cat([z,tomat(INITIAL)[None,None]],-1)
            self.state=p0,z,h
        else:
            raw=self.feature(cmd,packet)
            logits,worlds,latent,self.h=self.model.read(t.from_numpy(raw[None,None]),
                                     tomat(packet)[None,None],1,self.h)
            p0=logits[:,0].softmax(-1)
            z=worlds[:,0]
            h=latent[:,0]
            part=self.model.drive(h)
            a=part[:,6:].sigmoid()
            b=self.model.center0+self.model.span0*part[:,:6].tanh()
            base=self.model.device0
            theta=t.cat([base[:6]+a*(b-base[:6]),a],-1)
            if self.name in ("fixed","original"):
                theta=base[None]
            if self.name!="worlds":
                z=(p0[...,None]*z).sum(1,keepdim=True)
                p0=t.ones_like(p0[:,:1])
            self.state=(p0,t.cat([z,theta[:,None].expand(-1,z.shape[1],-1)],-1),h)
        self.prev=np.array([cmd],"f")
        self.rx=np.array(packet,"f",copy=True)
        if self.old is None:
            return raw

    @t.inference_mode()
    def preview(self,ref,choices):
        n,k,h=choices.shape
        assert n==1 and ref.shape==(1,h)
        law=old.params(k)
        y=tomat(self.rx)[None]
        u=tomat(self.prev)
        if self.name in ("neural","T_neural"):
            path=pred.teval.diag.neural(self.model,self.state,u,y,ref,choices,law,True)
            return path[:,:,None]
        z=self.state[1]
        width=z.shape[1]
        assert z.shape==(1,width,31) and width in (1,6)
        out=t.empty(1,k,width,h,11)
        args=[z.contiguous(),u,choices.contiguous(),y,ref.contiguous(),law,out]
        assert all(q.is_cpu and q.is_contiguous() and q.dtype==t.float32 for q in args)
        library()(THREADS,k,width,h,*[q.data_ptr()for q in args])
        return out

    @t.inference_mode()
    def solve(self,ref,incumbent,rule,heads):
        assert self.name in batch.TESTS[rule]
        assert self.count==180-len(ref)
        before=tomat(incumbent)[None]
        w=self.state[0]
        if self.name=="T_neural":
            w=t.ones_like(w[:,:1])
        target=tomat(ref)[None]
        if rule=="fixed":
            options=tomat(p.sim.static_menu(ref[None],incumbent[None],1))
            path=self.preview(target,options)
        else:
            basis=search.basis(len(ref),1,before)
            first=search.first(before,basis,1)
            left=self.preview(target,first)
            more=search.second("mean_dir",left,w,target,before,basis,1)
            path=t.cat([left,self.preview(target,more)],1)
            options=t.cat([first,more],1)
        costs=p.old.summary(path,target)
        gain=costs[:,:1,:,0]-costs[...,0]
        sample=costs[...,1:]-costs[:,:1,:,1:]
        grid=sample
        if rule in ("guard","native"):
            high_i,eng_i,high_s,eng_s=path[...,7:].unbind(-1)
            native=t.stack((high_i.amax(-1),eng_i.mean(-1).sqrt(),high_s.amax(-1),eng_s.mean(-1).sqrt()),-1)
            grid=native-native[:,:1]
        g=(gain*w[:,None]).sum(-1)
        avg=lambda a:(a*w[:,None,:,None]).sum(2)
        b=t.maximum(avg(sample),avg(grid))
        prob=t.zeros_like(g)
        if rule=="guard":
            cap=t.cat((g[...,None],avg(10.*sample),avg(10.*grid),
                         g.new_full((1,17,1),len(ref)/20.),g.new_zeros((1,17,fit.WIDTH-10))),-1)
            prob=t.stack([net(cap)for net in heads.values()]).sigmoid().amax((0,3))
        valid=(g>.01)&(b<=1.e-7).all(-1)&(prob<=.15)
        valid[:,0]=True
        rank=t.where(valid,g,-t.inf)
        rank[:,0]=0.
        best=int(rank[0].argmax())
        return options[0,best].numpy().copy(),best,valid[0].numpy().copy(),prob[0].numpy().copy()


def pilot():
    heads=setup()
    pred.setup()
    cuda=batch.swap.gate()
    v,h=batch.pilot_case()
    hist=batch.legal(v)
    tests=[]
    for m in (*batch.MODELS,"original"):
        t.manual_seed(6101)
        if m in pred.OLD:
            net=fetch(m,6101)
            gpu=pred.fetch(m,6101)
        else:
            net=model.Joint(pred.base(m)).eval()
            gpu=model.Joint(pred.base(m)).eval().cuda()
            gpu.load_state_dict(net.state_dict())
        devices=[]
        for j in (0,2,4,6):
            dev=Device(net,m)
            x=dev.warm(hist,j)
            y=dev.absorb(v["cmd"][j,159],v["packet"][j,159])
            if m not in pred.OLD:
                q=model.features(batch.subset(hist,slice(j,j+1)))[0]
                np.testing.assert_array_equal(q[:-1],x)
                np.testing.assert_array_equal(q[-1],y)
            devices.append(dev)
        for r,method in batch.JOBS:
            if m!=method:
                continue
            choices,info,mask,prob,_=batch.select(m,gpu,r,cuda,hist,v["ref"][:,:20],np.zeros((8,20),"f"),True)
            cases=[]
            for j,dev in enumerate(devices):
                u,k,admit,pr=dev.solve(v["ref"][2*j,:20],np.zeros(20,"f"),r,heads)
                cases.append((int(k!=info[2*j,0]),int((admit!=mask[2*j]).sum()),
                              abs(u-choices[2*j]).max(),abs(pr-prob[2*j]).max()))
            a=np.asarray(cases)
            tests.append(dict(model=m,rule=r,cases=len(cases),index=int(a[:,0].sum()),
                         mask=int(a[:,1].sum()),plan=float(a[:,2].max()),risk=float(a[:,3].max())))
            print(tests[-1],flush=True)
    assert len(tests)==28
    write(S/"cpu_pilot.json",dict(tests=tests,code=version(),
              library=hashlib.sha256(code().encode()).hexdigest()))


if __name__=="__main__":
    pilot()
