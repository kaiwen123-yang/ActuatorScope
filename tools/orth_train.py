"""AS-009OT. Protect physical tangent directions; train on decision costs and trajectories."""
import argparse
import hashlib
import time

import jax
import jax.numpy as j
import numpy as np
import optax
from flax import serialization
from scipy.io import loadmat

import causal_kernel as ck
import joint_id
import mm_train as mm
import mm_physics as dyn
from orth_loss import decision

BASE=ck.LOCAL/"orth"
WEIGHTS=BASE/"models"
NAMES=("both","orth","decision","muonly","gru","naid")
SEEDS=mm.SEEDS


def family(name):
    return name if name in ("gru","naid") else "query"


def factors(name):
    return (0 if name in ("old","decision") else 1 if name=="muonly" else 2,
            0. if name in ("orth","old") else .20)


def residual_projector(A, physical):
    # A is the robust whitened, scaled history Jacobian. Eliminate nuisance
    # columns in observation space, and remove redundant directions on the right.
    keep=[i for i in range(11) if i not in physical]
    x=A[:,:,keep]
    y=A[:,:,physical+[11,12,13,14]]
    y=y-x@(np.linalg.pinv(x,rcond=1.e-7)@y)
    L,R=y[:,:,:len(physical)],y[:,:,len(physical):]
    C=L.swapaxes(1,2)@R
    Q=np.eye(4)-np.linalg.pinv(C,rcond=1.e-7)@C
    return .5*(Q+Q.swapaxes(1,2)),C


def projectors(pre):
    _,r,J=pre[:3]
    A=J.astype(float)/(1.+(r.astype(float)[:,:,None]/3.)**2)**.25
    result=[np.broadcast_to(np.eye(4),(len(A),4,4))]
    for protected in ([9],[8,9,10]):
        Q,C=residual_projector(A,protected)
        assert np.max(abs(Q@Q-Q))<1.e-6
        assert np.max(np.linalg.norm(C@Q,axis=(1,2))/(np.linalg.norm(C,axis=(1,2))+1.e-10))<1.e-5
        result.append(Q)
    return np.stack(result,axis=1).astype("f")


def network(group):
    einit,encode=joint_id.encoder(group)
    head=mm.AdaptiveHead()
    def init(key,h):
        a,b=jax.random.split(key)
        zz=j.zeros((len(h),15))
        return einit(a,h),head.init(b,j.zeros((len(h),11)),zz,j.zeros((len(h),96)),zz,zz,zz,j.asarray(0))

    def infer(w,h,prep,p,mode,cal):
        z,r,J,info,uniq,total,Q=prep
        # Extra information from one selected independent experiment is assimilated
        # after reset. Precision=0 reproduces the passive experiment exactly.
        target,weight=cal[:,:3],cal[:,3:]
        D=j.pad(weight,((0,0),(8,4)))
        T=j.pad(target,((0,0),(8,4)))
        A=J.at[:,:,11:].set(J[:,:,11:]@Q)
        L=j.log1p(j.expm1(uniq)+D)
        intens=j.log1p(j.expm1(total)+D)
        conf=1.-j.exp(-L)
        iflag=j.asarray(0)
        context=z.at[:,8:11].add((target-z[:,8:11])*weight/(1.+weight))
        out=head.apply(w[1],encode(w[0],h),context,r,conf,L,intens,iflag)
        def one(z,r,A,c,o,t,d,q):
            center,packets,penal,damp=j.split(o,(15,27,42))
            center=j.tanh(center)*j.array([.25]*8+[0.,.4,.25]+[1.]*4)*(1.25-.5*c)
            center=center.at[11:].set(q@center[11:])
            precision=j.repeat(j.exp(1.25*j.tanh(packets)).reshape(6,1,2),8,axis=1).reshape(96)
            reg=.5*j.exp(1.4*(.5-c)+1.6*j.tanh(penal))
            damping=.75*j.exp(.7*(.5-c)+1.6*j.tanh(damp))
            # Combine the independent calibration quadratic with the prior.
            new_center=(reg*center+d*t)/(reg+d)
            fit=dyn.solve(z,r,A,new_center,precision,reg+d,damping,j.ones(15))
            b=q@fit[11:]
            b=b/j.maximum(1.,j.max(j.abs(b))/1.5)
            return fit.at[11:].set(b),center
        fit,center=jax.vmap(one)(z,r,A,conf,out,T,D,Q)
        y,state,hist=jax.vmap(dyn.forecast)(fit,h,p)
        return y,state,hist,fit,center
    return init,infer


def training_data():
    h,p,y=mm.data("train")
    raw=loadmat(mm.BASE/"train_inputs.mat",variable_names=["plan"])["plan"][:,:,0].T
    return h,p,y,raw.astype("f")


def train(group,models,seeds):
    init,run=network(group)
    h,p,y,ref=training_data()
    prep=mm.prepare(h)
    masks=projectors(prep)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5,1e-4,20,mm.STEPS,5e-6),weight_decay=1e-4))
    def loss(w,h,pre,p,y,ref,coef):
        pred,_,r,sol,center=run(w,h,pre,p,None,j.zeros((len(h),6)))
        rho=lambda a:j.mean(j.sqrt(1.+a*a)-1.)
        err=100*(pred-y)
        pos=rho(err)+2*rho(err[:,1:]-err[:,:1])+.015*rho(r)+.002*(j.mean(center**2)+j.mean(sol[:,11:]**2))
        ctrl=decision(pred,y,ref)
        return pos+coef*ctrl,(pos,ctrl)
    @jax.jit
    def update(w,opt,h,pre,p,y,ref,coef):
        (v,parts),g=jax.value_and_grad(loss,has_aux=True)(w,h,pre,p,y,ref,coef)
        u,opt=tx.update(g,opt,w)
        return optax.apply_updates(w,u),opt,j.stack([v,*parts,optax.global_norm(g)])
    for model in models:
        level,coef=factors(model)
        for seed in seeds:
            dest=WEIGHTS/f"{model}_{seed}"
            if dest.with_suffix(".msgpack").exists():
                print("Already trained",dest.name)
                continue
            t=time.monotonic()
            key=jax.random.key(seed)
            w=init(key,h[:1])
            num=sum(a.size for a in jax.tree.leaves(w))
            st=tx.init(w)
            gen=np.random.default_rng(seed)
            trace=[]
            print("Start",model,seed,num,flush=True)
            for s in range(mm.STEPS):
                ix=gen.integers(len(h),size=mm.BATCH)
                tix=ix%len(p)
                batch=tuple(a[ix] for a in prep)+(masks[ix,level],)
                w,st,v=update(w,st,h[ix],batch,p[tix],y[tix],ref[tix],j.float32(coef))
                trace.append(v)
                if (s+1) in (1,10,100,200,300,400):
                    print(model,seed,s+1,np.asarray(v),round(time.monotonic()-t,2),flush=True)
                    assert np.isfinite(np.asarray(v)).all()
            values=np.asarray(jax.device_get(trace))
            assert np.isfinite(values).all() and np.max(values[:,-1])>0
            buf=serialization.to_bytes(w)
            np.savez(dest.with_suffix(".npz"),sha=hashlib.sha256(buf).hexdigest(),
                     params=num,trace=values,seconds=time.monotonic()-t)
            dest.with_suffix(".msgpack").write_bytes(buf)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",nargs="+",default=list(NAMES),choices=NAMES)
    parser.add_argument("--seed",nargs="+",type=int,default=list(SEEDS),choices=SEEDS)
    args=parser.parse_args()
    assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    for group in ("query","gru","naid"):
        models=[x for x in args.models if family(x)==group]
        if models:
            train(group,models,args.seed)
