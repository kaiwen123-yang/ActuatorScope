"""Two load coordinates in one shared drive. At branch state z, e=z23, dry magnitude=z31."""
from base39 import *
from functools import lru_cache
import ctypes as ct
import fcntl
import subprocess as sp
import torch as t
import servo39
import laws37
from alias_data39 import F


def source():
    s=servo39.code()
    def change(before,after,count=1):
        nonlocal s
        assert s.count(before)==count,before
        s=s.replace(before,after)
    change("kp,kd,speed,emf,ratio,band,shape;","kp,kd,speed,emf,ratio,band,shape,extra;")
    change("P(28),P(29),P(30)}","P(28),P(29),P(30),P(31)}")
    change("-external)/j","-external-extra*clip(x.w/.04f,-1.f,1.f))/j")
    change("index/31","index/32")
    change("index%31","index%32")
    change("(arm*W+world)*31","(arm*W+world)*32")
    change("mode==2?31:1","mode==2?32:1")
    change("int servo_effect(","int alias_effect(")
    return s


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    s=source()
    lib=F/"kernel"/("model_"+hashlib.sha256((s+arch).encode()).hexdigest()[:22]+".so")
    with (F/"kernel/nvcc.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            path=lib.with_suffix(".cu")
            tmp=lib.with_suffix(".part")
            path.write_text(s)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(path),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).alias_effect
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    return f


def rollout(z,last,actions,y=None,goal=None,coeff=None,grad=None):
    n,w,_=z.shape
    k,h=actions.size(1),actions.size(-1)
    assert z.shape==(n,w,32) and last.shape==(n,)and 0<n*w*k*h*32<2**30 and z.dtype==t.float32
    if grad is None:
        mode=int(y is not None)
        assert actions.shape==(n,k,h)
        if mode:
            assert y.shape==(n,3) and goal.shape==(n,h) and coeff.shape==(k,5)
        out=z.new_empty(n,k,w,h,11)
        der=None
    else:
        mode=2
        assert grad.shape==(n,k,w,h,11) and actions.shape==(n,k,w,h)
        out=None
        der=z.new_empty(n,k,w,32)
    args=[a.contiguous().float()if a is not None else None for a in (z,last,actions,y,goal,coeff,out,grad,der)]
    assert all(q is None or (q.is_cuda and q.device==z.device)for q in args)
    rc=kernel()(n,k,w,h,mode,*[a.data_ptr()if a is not None else None for a in args],
                   t.cuda.current_stream(z.device).cuda_stream)
    if rc:
        raise RuntimeError(rc)
    return der.sum(1)if mode==2 else out


class Branch(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,last,actions,y,goal,coeff):
        assert not any(x.requires_grad for x in (last,actions,y,goal,coeff))
        out=rollout(z,last,actions,y,goal,coeff)
        ctx.save_for_backward(z,last,out[...,0].contiguous())
        return out

    @staticmethod
    def backward(ctx,dy):
        return rollout(*ctx.saved_tensors,grad=dy),None,None,None,None,None


def branch(z,last,actions,y,goal,coeff):
    return Branch.apply(z.float(),last,actions,y,goal,coeff)


def pilot():
    from latent_predict38 import tensor,setup
    import program_data38 as u
    import servo_check39 as other
    from inspect import getsource
    setup()
    v,g=u.data(u.PILOT),u.data(u.PILOT,True)
    rng=np.random.default_rng(3906991)
    z=np.concatenate((g["target"][:48,-1],g["program"][:48,-1]),1).reshape(8,6,31)
    z[:,:,14]+=.293
    z[:,:,15]+=.237
    z[:,:,29]=.022
    z[:,:,30]=.44
    z[:,:,0]+=rng.normal(0,.0003,(8,6))
    z=tensor(z)
    last=tensor(v["cmd"][:8,-1])
    y=tensor(v["packet"][:8,-1])
    goal=tensor(v["ref"][:8,:5])
    cmd=tensor(v["open"][:8,:3,:5])
    coeff=laws37.config((laws37.CONTINUE,)*3,z.device)
    plain=t.cat((z,t.zeros_like(z[...,:1])),-1)
    raw=servo39.dyn.solve(z,last,cmd,y,goal,coeff)
    test=rollout(plain,last,cmd,y,goal,coeff)
    assert t.equal(test,raw)
    active=t.cat((z,tensor(rng.uniform(.04,.15,size=(8,6,1)))),-1).requires_grad_(True)
    out=branch(active,last,cmd,y,goal,coeff)
    w=tensor(rng.normal(size=out.shape))
    (w*out).sum().backward()
    # Reuse our independent PyTorch midpoint reference with the single new load contribution.
    code=getsource(other.rhs)
    assert "band,shape=p" in code and "-ext)/J" in code
    code=code.replace("band,shape=p","band,shape,friction=p").replace("-ext)/J","-ext-friction*(w/.04).clamp(-1.,1.))/J")
    ns={"t":t,"shaft":other.shaft}
    exec(code+"\n"+getsource(other.reference),ns)
    cpu=active.detach().double().cpu().requires_grad_(True)
    value=ns["reference"](cpu,last.double().cpu(),out[...,0].detach().double().cpu())
    (value*w.cpu()).sum().backward()
    err=abs(value.detach()-out.detach().cpu()).amax((0,1,2,3))
    den=cpu.grad.norm(dim=(0,1))
    grad=(cpu.grad-active.grad.cpu()).norm(dim=(0,1))/den.clamp_min(1.e-6)
    print("peak",err.tolist(),grad.tolist(),flush=True)
    assert (den>1.e-6).all() and err.max()<.0002 and grad.max()<.006
    write(F/"report/flow_check.json",dict(prior_equal=True,states=48,candidates=3,horizon=5,
         source=signed(__file__,other.__file__,servo39.__file__),difference=err.tolist(),relative=grad.tolist()))


if __name__=="__main__":
    pilot()
