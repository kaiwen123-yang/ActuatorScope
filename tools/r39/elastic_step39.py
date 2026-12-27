"""Neural-physical counterfactual model. K and b act throughout the integration step, no post-hoc correction."""
from base39 import *
from functools import lru_cache
import ctypes as ct
import fcntl
import subprocess as sp
import torch as t
import arrival_step39 as predecessor
import servo_check39 as ref
import elastic_plant39 as plant
from servo_check39 import shaft
from elastic_plant39 import R,ROOT
from arrival_step39 import LATE,LATE_ID,COUNT
from latent_predict38 import tensor,setup
from jobs39 import job,run

MATH=R/"elastic_step_pilot.json"


def code(detail=False):
    src=predecessor.code(detail)
    key="-external-extra*clip(x.w/.04f,-1.f,1.f)"
    assert src.count(key)==1
    return src.replace(key,"-external*x.q-extra*x.w").replace("int arrival39(","int coupled39(")


def source():
    return {**predecessor.source(),**signed(__file__,plant.__file__,ref.__file__),
         "stiffness":hashlib.sha256(code(False).encode()).hexdigest(),
         "sampled":hashlib.sha256(code(True).encode()).hexdigest()}


@lru_cache(None)
def kernel(detail):
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    src=code(detail)
    lib=ROOT/"kernel"/("elastic_"+hashlib.sha256((src+arch).encode()).hexdigest()[:24]+".so")
    with (ROOT/"kernel/nvcc.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            path=lib.with_suffix(".cu")
            tmp=lib.with_suffix(".part")
            path.write_text(src)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(path),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).coupled39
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

def frame(actor,z,h,prev,seen,cmd,mode):
    if mode=="static":
        early=late=z
        memory=h
    else:
        early,depart=actor.update_coefficients(z,prev,prev,seen,h)
        if mode=="arrival":
            late,memory=actor.update_coefficients(z,cmd,prev,seen,h)
        else:
            assert mode=="before"
            late,memory=early,depart
    out=step(early,late,prev,cmd)
    state=t.cat((out[...,11:],z[...,8:]),-1)
    tau=z[...,23]*state[...,2]+z[...,31]*state[...,3]
    return state,memory,t.cat((out[...,:11],tau[...,None]),-1)


def reference(state,previous,cmd):
    # Float64 independent mechanics, no CUDA function in the reference graph.
    x=state[:,:8].unbind(-1)
    p=list(state[:,8:32].unbind(-1))
    late=state[:,32:].unbind(-1)
    sample=[]
    def rhs(x,q,drive):
        a,v,b,w,iq,r,z,h=x
        j,_,_,_,mu,L,_,_,eta,_,_,factor,pole,limit,drag,load,kp,kd,rate,emf,gain,band,shape,dry=q
        tau=shaft(x,q)
        error=(kp*(r-a)-kd*v)/.60
        dead=(error-band).relu()-(-band-error).relu()
        request=(1.-shape)*t.maximum(-limit,t.minimum(limit,dead))+shape*dead/(1.+(dead/limit).square()).sqrt()
        resistance=mu*((1-eta)*z+eta*h)*(1.+factor*abs(tau).clamp_max(2.))
        decay=L/(1.+100.*w*w)
        return (v,(.60*iq-tau-.025*v)/.00145,w,
               (tau-.055*w-resistance-drag*w*abs(w)-load*b-dry*w)/j,
               rate*(request-iq)-emf*v,gain*pole*(drive-r),
               (w-abs(w)*z)/.014-decay*z,(w-abs(w)*h)/.045-.13*decay*h)
    history=[x]
    for r in range(20):
        a=(1.+r-p[6]).clamp(0.,1.)
        drive=(1.-a)*previous+a*cmd
        q=p.copy()
        for k,b in zip(LATE_ID,late,strict=True):
            q[k-8]=(1.-a)*p[k-8]+a*b
        k1=rhs(x,q,drive)
        mid=tuple(o+.0005*b for o,b in zip(x,k1))
        k2=rhs(mid,q,drive)
        x=tuple(o+.001*b for o,b in zip(x,k2))
        history.append(x)
        sample.append(t.stack((x[4],shaft(x,q),x[2],x[5]),-1))
    weights=(1.-abs(t.arange(21)-(20.-p[7])[:,None])).relu()
    packet=[(t.stack([v[j] for v in history],-1)*weights).sum(-1) for j in (0,1,4)]
    current=t.stack([v[4]for v in history],-1)
    torque=t.stack([shaft(v,p)for v in history],-1)
    def peaks(v):
        return [abs(v).max(-1).values,t.trapezoid(v.square(),dim=-1)/20.]
    return t.stack([cmd,*packet,x[2],torque[:,-1],x[4],*peaks(current),*peaks(torque),*x],-1),t.stack(sample,1)


def numeric():
    setup()
    import program_data38 as program
    x,h=program.data(program.PILOT),program.data(program.PILOT,True)
    rng=np.random.default_rng(392112)
    n=192
    z=np.concatenate([h["target"][:n,-1],h["program"][:n,-1],rng.uniform(.01,.15,(n,1))],-1)
    z[:,23]=rng.uniform(.4,8.,n)
    z[:,31]=.010*np.sqrt(z[:,23])
    z[:,14]=np.arange(n)%18+.465
    z[:,15]+=.275
    z[:,0]+=rng.normal(0,.00025,n)
    z[:,29]=.023
    z[:,30]=.43
    past=tensor(x["cmd"][:n,-1])
    cmd=tensor(x["open"][:n,0,0])
    early=tensor(z)
    after=tensor(z)
    ids=list(LATE_ID)
    after[:,ids]*=tensor(rng.uniform(.90,1.11,(n,9)))
    packed=join(early,after).requires_grad_()
    result=Phase.apply(packed,past,cmd)
    w=tensor(rng.normal(size=(n,19)))
    (result*w).sum().backward()
    cpu=packed.detach().cpu().double().requires_grad_()
    v,path=reference(cpu,past.double().cpu(),cmd.double().cpu())
    (v*w.cpu()).sum().backward()
    gap=abs(v-result.detach().cpu()).amax(0).detach().numpy()
    scale=cpu.grad.norm(dim=0)
    derivative=((cpu.grad-packed.grad.cpu()).norm(dim=0)/scale.clamp_min(1.e-7)).numpy()
    with t.no_grad():
        act,body=step(early,after,past,cmd,True)
        assert t.equal(act,result)
        detail=abs(path.detach()-body.cpu()).amax((0,1)).numpy()
        free=early.clone()
        free[:,23]=free[:,31]=0.
        free1=after.clone()
        free1[:,23]=free1[:,31]=0.
        same=step(free,free1,past,cmd)
        assert t.equal(same,predecessor.step(free,free1,past,cmd))
        z0=early.clone()
        z0[:,14]=0.
        z1=z0.clone()
        z1[:,ids]=after[:,ids]
        instant=step(z0,z1,past,cmd)
        clear=step(z1,z1,past,cmd)
        zero=float(abs(instant-clear).max())
        # Also exercise an exact integer clock, including a full nineteen-step prefix.
        z0[:,14]=(t.arange(n,device="cuda")%20).float()
        a=step(z0,z1,past,cmd,True)[1]
        b=step(z0,z0,past,past,True)[1]
        mask=t.arange(1,21,device="cuda")[None]<=z0[:,14:15]
        assert t.equal(a[mask],b[mask])
        support=int(mask.sum())
    print("states",n,"gap",gap.max(),"trace",detail.max(),"zero",zero,
          "vjp",derivative.max(),"min_norm",float(scale.min()),"prefix",support,flush=True)
    print("relative vjp",derivative.tolist(),flush=True)
    assert gap.max()<2.e-4 and detail.max()<2.e-4 and zero<2.e-4 and float(scale.min())>1.e-6
    assert derivative.max()<.006
    write(MATH,dict(source=source(),states=n,same=True,prefix_tics=support,outputs=gap.tolist(),
          trajectory=detail.tolist(),gradient=derivative.tolist(),no_delay=zero,reference=program.PILOT))


if __name__=="__main__":
    if sys.argv[1]=="numeric":
        numeric()
    else:
        run("elasticmotor",[job("mechanics",["elastic_step39.py","numeric"],[MATH],
              sources=[Path(q.__file__)for q in (predecessor,predecessor.old,ref,plant)],
              pool="gpu")],dict(cpu=1,gpu=1),reserve=21000,check="--check"in sys.argv)
