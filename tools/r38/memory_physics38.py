"""The same U integrator, also returning hidden end states to the next physical assimilation."""
import ctypes as ct
import fcntl
from functools import lru_cache
import os
import hashlib
import subprocess as sp
import torch as t
from core38 import D,SRC,signed
import program_mechanics38 as physics

M=D/"memory"
for section in ("tmp","models","results","data","pred","control","state","device"):
    (M/section).mkdir(exist_ok=True,parents=True)
S=M/"results"
VARS=("a","v","q","w","i","r","z","h")


def signature():
    return signed(__file__,physics.__file__,SRC/"latent38.cu")


def code():
    src=physics.code()
    assert src.count("const float *b=adj+6*(traj*h+t);")==1
    a=src.index("const float *b=adj+6*(traj*h+t);")
    b=src.index("if(feedback){",a)
    # Return the actually sampled packet plus the eight end-of-frame state variables.
    # Only the final state participates in backpropagation across real observation blocks.
    grad=" + ".join(f"b[{i}]*x.{k}.d"for i,k in enumerate(VARS))
    values="".join(f"p[{i+3}]=x.{k}.v;"for i,k in enumerate(VARS))
    repl="""if(t+1==h){
              const float *b=adj+8*traj;
              accum="""+grad+""";
            }
        }else{
            float *p=out+11*(traj*h+t);
            p[0]=A.v;p[1]=V.v;p[2]=I.v;
            """+values+"\n            "
    src=src[:a]+repl+src[b:]
    src=src.replace("int advance_program(","int history_step(")
    assert src.count("int history_step(")==1
    return src


@lru_cache(None)
def fn():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    cpp=code()
    so=M/"tmp"/("history_"+hashlib.sha256((cpp+arch).encode()).hexdigest()[:20]+".so")
    with (M/"tmp/cuda.lock").open("a")as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if not so.exists():
            src=so.with_suffix(".cu")
            tmp=so.with_suffix(".part")
            src.write_text(cpp)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                   "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(src),"-o",str(tmp)],check=True)
            tmp.replace(so)
    f=ct.CDLL(str(so)).history_step
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    f.restype=ct.c_int
    return f


def forward(z,last,cmd,adj=None):
    n,k=cmd.shape
    w=z.size(1)
    assert last.shape==(n,) and z.shape==(n,w,31) and n>0 and 0<k<=224
    if adj is None:
        mode=0
        out=z.new_empty((n,w,k,11),dtype=t.float32)
        grad=None
    else:
        assert adj.shape==(n,w,8)
        mode=2
        out=None
        grad=z.new_empty(z.shape,dtype=t.float32)
    args=[v.float().contiguous()if v is not None else None for v in
            (z,last,cmd,None,None,None,out,adj,grad)]
    assert all(v is None or v.is_cuda and v.device==z.device for v in args)
    result=fn()(n,1,w,k,mode,*[v.data_ptr()if v is not None else None for v in args],
                      t.cuda.current_stream(z.device).cuda_stream)
    if result:
        raise RuntimeError(result)
    return grad if adj is not None else out


class Step(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,prev,cmd):
        assert not prev.requires_grad and not cmd.requires_grad
        ctx.save_for_backward(z,prev,cmd)
        return forward(z,prev,cmd)[:,:,-1,3:].contiguous()

    @staticmethod
    def backward(ctx,gradient):
        return forward(*ctx.saved_tensors,adj=gradient),None,None


def end(z,prev,cmd):
    return Step.apply(z,prev,cmd)
