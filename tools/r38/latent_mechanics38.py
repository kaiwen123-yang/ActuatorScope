"""Reduced 1 ms midpoint integration for six legal hypotheses, on a single CUDA device."""
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import os
import subprocess as sp
import torch as t
from core38 import SRC
from latent_data38 import N


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    cu=SRC/"latent38.cu"
    name=hashlib.sha256(cu.read_bytes()+arch.encode()).hexdigest()[:20]
    lib=N/"tmp"/("mech_"+name+".so")
    with (N/"tmp/nvcc.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(".part")
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(cu),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).advance_latent
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    return f


def launch(z,previous,actions,packet=None,target=None,laws=None,adj=None):
    n,k,h=actions.shape
    w=z.size(1)
    assert z.shape==(n,w,24) and previous.shape==(n,)
    assert n*k*h*w*24<2**30
    if adj is not None:
        assert adj.shape==(n,k,w,h,6) and packet is target is laws is None
        mode=2
        out=None
        grad=z.new_empty(n,k,w,24)
    else:
        if packet is not None:
            assert packet.shape==(n,3) and target.shape==(n,h) and laws.shape==(k,5)
            mode=1
        else:
            assert target is laws is None
            mode=0
        out=z.new_empty((n,k,w,h,11))
        grad=None
    argv=(z,previous,actions,packet,target,laws,out,adj,grad)
    assert all(a is None or (a.is_cuda and a.is_contiguous() and a.dtype==t.float32
                             and a.device==z.device) for a in argv)
    assert z.device.index==t.cuda.current_device()
    rc=kernel()(n,k,w,h,mode,*[a.data_ptr() if a is not None else None for a in argv],
                t.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError("CUDA launch "+str(rc))
    return grad.sum(1) if mode==2 else out


class Mechanism(t.autograd.Function):
    """Differentiate initial states and physical coefficients only. Supplied actions are data."""
    @staticmethod
    def forward(ctx,z,prev,plans):
        assert not prev.requires_grad and not plans.requires_grad
        ctx.save_for_backward(z,prev,plans)
        return launch(z,prev,plans)[...,1:7].contiguous()

    @staticmethod
    def backward(ctx,cotangent):
        return launch(*ctx.saved_tensors,adj=cotangent.contiguous()),None,None


def predict(z,prev,plans):
    return Mechanism.apply(z.float().contiguous(),prev.float().contiguous(),plans.float().contiguous())


@t.no_grad()
def feedback(z,prev,adjust,packet,ref,laws):
    return launch(*[a.float().contiguous() for a in (z,prev,adjust,packet,ref,laws)])
