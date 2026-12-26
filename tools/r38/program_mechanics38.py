"""Learn a common continuous drive law. Forward-mode derivatives cover 24 mechanical and 7 drive coordinates."""
from pathlib import Path
from functools import lru_cache
import hashlib,os,fcntl
import subprocess as sp
import ctypes as ct
import torch as t
from core38 import SRC
from program_data38 import U

DIM=31


def code():
    src=(SRC/"latent38.cu").read_text()
    def replace(x,y):
        nonlocal src
        assert src.count(x)==1,(x,src.count(x))
        src=src.replace(x,y)
    replace("struct X {","""
    __device__ inline D root_drive(D x){
        float y=sqrtf(x.v);
        return {y,.5f*x.d/y};
    }
    struct X {""")
    replace("D j,k,b,c,f,l,tx,rx,eta,asym,hard,dragforce,pole,limit,drag,external;",
        """D j,k,b,c,f,l,tx,rx,eta,asym,hard,dragforce,pole,limit,drag,external;
        D kp,kd,speed,emf,ratio,band,shape;""")
    replace("D r=clip((22.f*(x.r-x.a)-.17f*x.v)/.60f,0.f-limit,limit);","""
        D demand=(kp*(x.r-x.a)-kd*x.v)/.60f;
        D level=demand-clip(demand,0.f-band,band);
        D hard_cap=clip(level,0.f-limit,limit);
        D c0=level/limit;
        D smooth=level/root_drive(1.f+c0*c0);
        D r=hard_cap+shape*(smooth-hard_cap);""")
    replace("800.f*(r-x.i)-12.f*x.v,pole*(u-x.r)","speed*(r-x.i)-emf*x.v,ratio*pole*(u-x.r)")
    replace("P(20),P(21),P(22),P(23)};",
            "P(20),P(21),P(22),P(23),P(24),P(25),P(26),P(27),P(28),P(29),P(30)};")
    replace("index/24","index/31")
    replace("index%24","index%31")
    replace("(arm*W+world)*24","(arm*W+world)*31")
    replace("mode==2?24:1","mode==2?31:1")
    replace("int advance_latent(","int advance_program(")
    return src


@lru_cache(None)
def library():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    cpp=code()
    so=U/"tmp"/("drive_"+hashlib.sha256((cpp+arch).encode()).hexdigest()[:20]+".so")
    with (U/"tmp/build_cuda.lock").open("a")as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if not so.exists():
            src=so.with_suffix(".cu")
            tmp=so.with_suffix(".part")
            src.write_text(cpp)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(src),"-o",str(tmp)],check=True)
            tmp.replace(so)
    f=ct.CDLL(str(so)).advance_program
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    f.restype=ct.c_int
    return f


def solve(z,last,action,packet=None,ref=None,law=None,adj=None):
    n,k,h=action.shape
    worlds=z.size(1)
    assert z.shape==(n,worlds,DIM) and last.shape==(n,)
    assert 0<n*k*worlds*DIM*h<2**30
    if adj is not None:
        assert packet is ref is law is None and adj.shape==(n,k,worlds,h,6)
        mode=2
        output=None
        gradient=z.new_empty((n,k,worlds,DIM),dtype=t.float32)
    else:
        output=z.new_empty((n,k,worlds,h,11),dtype=t.float32)
        gradient=None
        mode=int(packet is not None)
        if mode:
            assert packet.shape==(n,3) and ref.shape==(n,h) and law.shape==(k,5)
        else:
            assert ref is law is None
    args=[v.float().contiguous() if v is not None else None for v in
            (z,last,action,packet,ref,law,output,adj,gradient)]
    assert all(v is None or v.is_cuda and v.device.index==t.cuda.current_device() for v in args)
    rc=library()(n,k,worlds,h,mode,*[v.data_ptr() if v is not None else None for v in args],
                 t.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(rc)
    return gradient.sum(1)if mode==2 else output


class Dynamics(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,prev,plan):
        assert not prev.requires_grad and not plan.requires_grad
        ctx.save_for_backward(z,prev,plan)
        return solve(z,prev,plan)[...,1:7].contiguous()

    @staticmethod
    def backward(ctx,gradient):
        return solve(*ctx.saved_tensors,adj=gradient),None,None


def predict(z,prev,plan):
    return Dynamics.apply(z.float(),prev.float(),plan.float())
