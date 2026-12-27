"""One drive interval. Current-dependent coefficients cannot affect mechanics before command delivery."""
from base39 import *
from functools import lru_cache
import ctypes as ct
import fcntl
import subprocess as sp
import torch as t
import step_layer39 as old

ROOT=OUT/"arrival"
for q in ("kernel","report","pilot","model","input","feature","label","decision"):
    (ROOT/q).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
LATE=("limit","drag","kp","kd","speed","emf","ratio","band","shape")
LATE_ID=(21,22,24,25,26,27,28,29,30)
COUNT=32+len(LATE)
assert COUNT==41


def code(detail=False):
    src=old.code()
    def sub(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    for x in ("index/","index%","(arm*W+world)*","mode==2?"):
        sub(x+"32",x+str(COUNT))
    sub("int new_step39(","int arrival39(")
    # Coordinates 0..31 are pre-actuation. Only nine quantities have alternate
    # values. The estimated transport and sampling clocks never see the new command.
    sub("#undef P","\n".join("    D later_"+q+"=P("+str(j+32)+");"for j,q in enumerate(LATE))+"\n    #undef P")
    old_drive="D drive=previous+(u-previous)*clip(float(r+1)-m.tx,0.f,1.f);"
    gate="""D exposed=clip(float(r+1)-m.tx,0.f,1.f);
            D drive=previous+(u-previous)*exposed;
            Motor effective=m;
            """
    gate+="\n            ".join(f"effective.{q}=m.{q}+exposed*(later_{q}-m.{q});"for q in LATE)
    sub(old_drive,gate)
    sub("x.plus(m.rhs(x,drive)","x.plus(effective.rhs(x,drive)")
    sub("x.plus(m.rhs(mid,drive)","x.plus(effective.rhs(mid,drive)")
    if detail:
        sub("out+19*(traj*h+t)","out+99*(traj*h+t)")
        sub("D current=x.i,shaft=m.torque(x);","""D current=x.i,shaft=m.torque(x);
            if(!grad){
                float *record=out+99*(traj*h+t)+19+4*r;
                record[0]=current.v;record[1]=shaft.v;record[2]=x.q.v;record[3]=x.r.v;
            }""")
    return src


def source():
    return {**signed(__file__,old.__file__,old.original.__file__),
           "regular":hashlib.sha256(code(False).encode()).hexdigest(),
           "observed":hashlib.sha256(code(True).encode()).hexdigest()}


@lru_cache(None)
def kernel(detail):
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    src=code(detail)
    lib=ROOT/"kernel"/("arrival_"+hashlib.sha256((src+arch).encode()).hexdigest()[:24]+".so")
    with (ROOT/"kernel/nvcc.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            path=lib.with_suffix(".cu")
            tmp=lib.with_suffix(".part")
            path.write_text(src)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(path),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).arrival39
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    return f


def invoke(z,prev,cmd,dy=None,detail=False):
    n=len(z)
    assert z.shape==(n,COUNT) and prev.shape==cmd.shape==(n,)and 0<n<2**24
    assert dy is None or (dy.shape==(n,19)and not detail)
    out=z.new_empty(n,99 if detail else 19)if dy is None else None
    grad=z.new_empty(n,COUNT)if dy is not None else None
    slots=[a.contiguous()if a is not None else None for a in (z,prev,cmd,None,None,None,out,dy,grad)]
    assert all(a is None or (a.is_cuda and a.dtype==t.float32 and a.device==z.device)for a in slots)
    rc=kernel(detail)(n,1,1,1,0 if dy is None else 2,*[a.data_ptr()if a is not None else None for a in slots],
        t.cuda.current_stream(z.device).cuda_stream)
    if rc:
        raise RuntimeError(rc)
    return out if dy is None else grad


class Phase(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,prev,cmd):
        assert not prev.requires_grad and not cmd.requires_grad
        ctx.save_for_backward(z,prev,cmd)
        return invoke(z,prev,cmd)

    @staticmethod
    def backward(ctx,adj):
        return invoke(*ctx.saved_tensors,adj),None,None


def join(prior,later):
    assert prior.shape==later.shape and prior.size(-1)==32
    return t.cat([prior,later[...,21:23],later[...,24:31]],-1)


def step(prior,later,prev,cmd,detail=False):
    assert prev.shape==cmd.shape==prior.shape[:-1]
    z=join(prior,later)
    args=(z.float().reshape(-1,COUNT),prev.float().reshape(-1),cmd.float().reshape(-1))
    if detail:
        assert not t.is_grad_enabled()
        v=invoke(*args,detail=True)
        return v[...,:19].reshape(*cmd.shape,19),v[...,19:].reshape(*cmd.shape,20,4)
    return Phase.apply(*args).reshape(*cmd.shape,19)
