"""One causal 20-ms update, with the eight terminal coordinates and a local state VJP."""
from base39 import *
from functools import lru_cache
import ctypes as ct
import fcntl
import subprocess as sp
import torch as t
import alias_flow39 as original

ROOT=OUT/"replay"
for section in ("kernel","fixed","report","test"):
    (ROOT/section).mkdir(parents=True,exist_ok=True)


def code():
    s=original.source()
    def change(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    change("int alias_effect(","int new_step39(")
    change("float *p=out+11*(traj*h+t);","float *p=out+19*(traj*h+t);")
    change("const float *b=adj+11*(traj*h+t);","const float *b=adj+19*(traj*h+t);")
    end="avqwirzh"
    change("p[10]=ss.v*.05f;","p[10]=ss.v*.05f;"+"".join(f"p[{11+j}]=x.{k}.v;"for j,k in enumerate(end)))
    change("b[10]*ss.d;","b[10]*ss.d;"+"".join(f"accum+=b[{11+j}]*x.{k}.d;"for j,k in enumerate(end)))
    return s


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    s=code()
    lib=ROOT/"kernel"/("step_"+hashlib.sha256((s+arch).encode()).hexdigest()[:24]+".so")
    with (ROOT/"kernel/nvcc.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            path=lib.with_suffix(".cu")
            tmp=lib.with_suffix(".part")
            path.write_text(s)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(path),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).new_step39
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    return f


def calculate(z,prev,cmd,grad=None):
    n=len(z)
    assert z.shape==(n,32) and prev.shape==cmd.shape==(n,)and 0<n<2**24
    assert grad is None or grad.shape==(n,19)
    out=z.new_empty(n,19)if grad is None else None
    derivative=z.new_empty(n,32)if grad is not None else None
    slots=[v.contiguous()if v is not None else None for v in (z,prev,cmd,None,None,None,out,grad,derivative)]
    assert all(v is None or (v.is_cuda and v.dtype==t.float32 and v.device==z.device)for v in slots)
    rc=kernel()(n,1,1,1,0 if grad is None else 2,*[v.data_ptr()if v is not None else None for v in slots],
                t.cuda.current_stream(z.device).cuda_stream)
    if rc:
        raise RuntimeError(rc)
    return out if grad is None else derivative


class Frame(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,prev,cmd):
        assert not prev.requires_grad and not cmd.requires_grad
        ctx.save_for_backward(z,prev,cmd)
        return calculate(z,prev,cmd)

    @staticmethod
    def backward(ctx,v):
        return calculate(*ctx.saved_tensors,grad=v),None,None


def step(state,prev,cmd):
    layout=state.shape[:-1]
    assert prev.shape==cmd.shape==layout and state.shape[-1]==32
    return Frame.apply(state.float().reshape(-1,32),prev.float().reshape(-1),cmd.float().reshape(-1)).reshape(*layout,19)


def replay(state,prev,commands):
    z=state
    out=[]
    for u in commands.unbind(-1):
        v=step(z,prev,u)
        out.append(v)
        z=t.cat((v[...,11:],z[...,8:]),-1)
        prev=u
    return t.stack(out,-2)


def test():
    import program_data38 as u
    import servo_check39 as ref
    from latent_predict38 import tensor,setup
    from inspect import getsource
    setup()
    v,g=u.data(u.PILOT),u.data(u.PILOT,True)
    rng=np.random.default_rng(391402)
    z=np.concatenate([g["target"][:48,-1],g["program"][:48,-1],rng.uniform(.01,.11,(48,1))],1).reshape(8,6,32)
    z[:,:,14]+=.293
    z[:,:,15]+=.237
    z[:,:,29]=.022
    z[:,:,30]=.44
    z[:,:,0]+=rng.normal(0,.0003,(8,6))
    z=tensor(z).requires_grad_(True)
    prev=tensor(v["cmd"][:8,-1])
    cmd=tensor(v["open"][:8,:3,:5])
    expanded=z[:,None].expand(-1,3,-1,-1)
    calls=cmd[:,:,None].expand(-1,-1,6,-1)
    out=replay(expanded,prev[:,None,None].expand(-1,3,6),calls)
    base=original.rollout(z.detach(),prev,cmd)
    assert t.equal(out[...,:11],base)
    assert t.equal(out[...,2+11],out[...,4])and t.equal(out[...,4+11],out[...,6])
    w=tensor(rng.normal(size=out.shape))
    (w*out).sum().backward()
    make=getsource(ref.rhs)
    assert make.count("band,shape=p")==make.count("-ext)/J")==1
    make=make.replace("band,shape=p","band,shape,friction=p").replace("-ext)/J","-ext-friction*(w/.04).clamp(-1.,1.))/J")
    slow=getsource(ref.reference)
    assert slow.count("*pair(torque)]")==1
    slow=slow.replace("*pair(torque)]","*pair(torque),*x]")
    ns={"t":t,"shaft":ref.shaft}
    exec(make+"\n"+slow,ns)
    cpu=z.detach().cpu().double().requires_grad_(True)
    other=ns["reference"](cpu,prev.cpu().double(),calls.double().cpu())
    (other*w.cpu()).sum().backward()
    scale=cpu.grad.norm(dim=(0,1))
    gradient=(cpu.grad-z.grad.cpu()).norm(dim=(0,1))/scale.clamp_min(1.e-7)
    error=abs(other.detach()-out.detach().cpu()).amax((0,1,2,3))
    print(error.tolist(),flush=True)
    print(gradient.tolist(),flush=True)
    assert (scale>1.e-6).all()and error.max()<2.e-4 and gradient.max()<.005
    write(ROOT/"report/step_check.json",dict(states=48,actions=3,frames=5,same_open=True,
         error=error.tolist(),gradient=gradient.tolist(),sources=signed(__file__,original.__file__,ref.__file__)))


if __name__=="__main__":
    test()
