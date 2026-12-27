"""Feedback rollout with the local derivative of the actual quantized branch.

Keeping the realized internal commands constant in the backward pass is exact
inside a fixed quantizer cell. It does not model the jump at its boundary.
"""
from base39 import OUT,CODE,SRC,signed
from functools import lru_cache
import ctypes as ct
import fcntl
import hashlib
import os
import subprocess as sp
import torch as t
import program_mechanics38 as dyn

TMP=OUT/"tmp"
TMP.mkdir(exist_ok=True)


def code():
    s=dyn.code()
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    replace("float u=actions[which*h+t];","float u=actions[(grad?traj:which)*h+t];")
    a=s.index("float sp=0.f")
    b=s.index("#pragma unroll",a)
    s=s[:a]+"""
        D ip=mag(x.i),sp=mag(m.torque(x)),ii=.5f*ip*ip,ss=.5f*sp*sp;
        """+s[b:]
    a=s.index("if(!grad){")
    b=s.index("D torque=m.torque(x);",a)
    s=s[:a]+"""
            D current=x.i,shaft=m.torque(x);
            // On a tie the earliest maximizer is retained.
            if(mag(current).v>ip.v)ip=mag(current);
            if(mag(shaft).v>sp.v)sp=mag(shaft);
            const float scale=r==19?.5f:1.f;
            ii=ii+scale*current*current;
            ss=ss+scale*shaft*shaft;
        }
        """+s[b:]
    replace("p[7]=ip;p[8]=ii*.05f;p[9]=sp;p[10]=ss*.05f;",
            "p[7]=ip.v;p[8]=ii.v*.05f;p[9]=sp.v;p[10]=ss.v*.05f;")
    replace("const float *b=adj+6*(traj*h+t);","const float *b=adj+11*(traj*h+t);")
    replace("accum+=b[0]*A.d+b[1]*V.d+b[2]*I.d+b[3]*x.q.d+b[4]*torque.d+b[5]*x.i.d;",
            """accum+=b[1]*A.d+b[2]*V.d+b[3]*I.d+b[4]*x.q.d+b[5]*torque.d+b[6]*x.i.d
              +b[7]*ip.d+.05f*b[8]*ii.d+b[9]*sp.d+.05f*b[10]*ss.d;""")
    replace("int advance_program(","int servo_effect(")
    return s


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    body=code()
    lib=TMP/("flow_"+hashlib.sha256((body+arch).encode()).hexdigest()[:24]+".so")
    with (TMP/"kernel.lock").open("a")as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not lib.exists():
            source=lib.with_suffix(".cu")
            source.write_text(body)
            target=lib.with_suffix(".part")
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                     "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(source),"-o",str(target)],check=True)
            target.replace(lib)
    f=ct.CDLL(str(lib)).servo_effect
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    return f


def vjp(z,last,u,dy):
    n,k,w,h=u.shape
    assert z.shape==(n,w,31) and last.shape==(n,) and dy.shape==(n,k,w,h,11)
    assert 0<n*k*w*h*31<2**30
    v=z.new_empty(n,k,w,31)
    args=[a.contiguous().float() if a is not None else None for a in (z,last,u,None,None,None,None,dy,v)]
    assert all(a is None or (a.is_cuda and a.device==z.device)for a in args)
    assert v.dtype==t.float32
    out=kernel()(n,k,w,h,2,*[a.data_ptr() if a is not None else None for a in args],
                 t.cuda.current_stream(z.device).cuda_stream)
    if out:
        raise RuntimeError(out)
    return v.sum(1)


class Servo(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,last,y,goal,offset,coeff):
        assert not any(v.requires_grad for v in (last,y,goal,offset,coeff))
        # Exactly the R38 U/M feedback model in the forward pass.
        values=dyn.solve(z,last,offset,y,goal,coeff)
        ctx.save_for_backward(z,last,values[...,0].contiguous())
        return values

    @staticmethod
    def backward(ctx,dy):
        dz=vjp(*ctx.saved_tensors,dy)
        return dz,None,None,None,None,None


def branch(z,last,y,goal,offset,coeff):
    return Servo.apply(z.float(),last.float(),y.float(),goal.float(),offset.float(),coeff.float())


def source():
    return signed(__file__,dyn.__file__,CODE/"tools/r38/latent38.cu")
