"""AS-009MP. Identifiability-conditioned, residual, adaptive transformer solver."""
import argparse
import hashlib
import time
import jax
import jax.numpy as j
import flax.linen as nn
from flax import serialization
import numpy as np
import optax
from scipy.io import loadmat

import causal_kernel as ck
import mm_physics as dyn
import joint_id

BASE = ck.LOCAL / "mismatch"
WEIGHTS = BASE / "models"
SEEDS = (5101,5102,5103)
MODELS = ("full","noinfo","nores","noadapt","gru","naid")
STEPS, BATCH = 400, 16


def data(split):
    assert split in ("train","train_constant","confirm")
    train = split != "confirm"
    raw=loadmat(BASE/(split+"_inputs.mat"),variable_names=["past","stress","plan"])
    if train:
        raw["q"]=loadmat(BASE/(split+"_labels.mat"),variable_names=["q"])["q"]
    table = "mismatch_constant.csv" if split=="train_constant" else "mismatch_manifest.csv"
    rows=[r for r in ck.read_rows(table) if r["split"]==("train" if train else "confirm")]
    assert len(rows)==768
    for k,r in enumerate(rows):
        assert int(r["local_column"])==k+1
        for name in ("past","stress","plan","q") if train else ("past","stress","plan"):
            arr = raw[name][:,:,k] if name in ("past","stress") else raw[name][:,k,:]
            assert ck.digest(arr)==r[name+"_sha256"]
    h = np.concatenate([raw[name][-120:,:6].transpose(2,0,1) for name in ("past","stress")])
    plans=raw["plan"].transpose(1,2,0)
    held=plans[...,(np.arange(200)//17)*17].astype("f")
    target=raw["q"].transpose(1,2,0) if train else plans.astype(float)
    assert h.shape==(1536,120,6) and held.shape==target.shape==(768,9,200)
    return h.astype("f"),held,target


def prepare(h):
    fn=jax.jit(jax.vmap(dyn.prepare))
    pieces=[jax.device_get(fn(h[i:i+128])) for i in range(0,len(h),128)]
    items=tuple(np.concatenate(a) for a in zip(*pieces))
    assert all(np.isfinite(a).all() for a in items)
    return items


def solve_one(z,r,J,confidence,output,mode):
    # Outputs specify a regularization center, time/channel weights and per-axis damping.
    # Keep inertia anchored to the physical reference, including for highly confident rows.
    use_info = mode!=1
    learned = mode!=3
    wide = mode!=2
    active=j.ones(15).at[11:].set(wide.astype(j.float32))
    prior, packets, penal, damp=j.split(output,(15,27,42))
    prior=j.tanh(prior)*j.array([.25]*8+[0.,.4,.25]+[1.]*4)
    conf=j.where(use_info,confidence, j.ones_like(confidence)*.5)
    # High-information directions receive less shrinkage and less neural prior.
    prior = prior*(1.25-.5*conf)*active
    w=j.exp(j.where(learned,1.25*j.tanh(packets),0.))
    precision=j.repeat(w.reshape(6,1,2),8,axis=1).reshape(96)
    reg=.5*j.exp(1.4*(.5-conf)+j.where(learned,1.6*j.tanh(penal),0.))
    damping=.75*j.exp(.7*(.5-conf)+j.where(learned,1.6*j.tanh(damp),0.))
    fitted=dyn.solve(z,r,J,prior,precision,reg,damping,active)
    return fitted,prior,reg,damping,precision


class AdaptiveHead(nn.Module):
    @nn.compact
    def __call__(self, encoding, z, r, info, unique, total, mode):
        size=len(z)
        r=r.reshape(size,6,8,2)
        summary=j.concatenate([j.arcsinh(r).mean(2),j.arcsinh(j.abs(r)).mean(2)],-1).reshape(size,-1)
        signal=j.concatenate([info,unique/6,total/8],-1)
        signal=j.where(mode==1,0.,signal)
        # The four residual variables are inactive in the no-residual variant.
        signal=j.where(mode==2,signal*j.tile(j.r_[j.ones(11),j.zeros(4)],3),signal)
        features=j.concatenate([encoding,summary,z[:,:11],signal],-1)
        hidden=nn.silu(nn.Dense(96)(features))
        hidden=hidden+nn.silu(nn.Dense(96)(hidden))
        return nn.Dense(57,kernel_init=nn.initializers.normal(.005))(hidden)


def ident_info(prep,mode):
    z,r,J,info,unique,total=prep
    # In nores remove nuisance columns too; the other parameters must not be
    # downweighted on the strength of a residual mechanism that is disabled.
    def narrow(_):
        return jax.vmap(dyn.confidence)(r,J.at[:,:,11:].set(0.))
    return jax.lax.cond(mode==2,narrow,lambda _: (info,unique,total),None)


def network(group):
    init_enc,encode=joint_id.encoder(group)
    head=AdaptiveHead()
    def init(key,h):
        a,b=jax.random.split(key)
        n=len(h)
        zeros=j.zeros((n,15))
        return init_enc(a,h),head.init(b,j.zeros((n,11)),zeros,j.zeros((n,96)),zeros,zeros,zeros,j.asarray(0))
    def predict(w,h,prep,p,mode):
        z,r,J=prep[:3]
        conf,unique,total=ident_info(prep,mode)
        x=encode(w[0],h)
        out=head.apply(w[1],x,z,r,conf,unique,total,mode)
        if group=="basis":  # Isolate the learned center without removing residual variables.
            out=out.at[:,11:15].set(0.)
        fit,prior,reg,damping,precision=jax.vmap(solve_one,in_axes=(0,0,0,0,0,None))(z,r,J,conf,out,mode)
        y,state,hist=jax.vmap(dyn.forecast)(fit,h,p)
        return y,state,hist,fit,prior,reg,damping,precision
    return init,predict


def train(args,group):
    init,predict=network(group)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5,1e-4,20,STEPS,5e-6),weight_decay=1e-4))

    def loss(w,h,prep,p,y,mode):
        f,_,r,fit,prior,reg,damping,precision=predict(w,h,prep,p,mode)
        robust=lambda a:j.mean(j.sqrt(1.+a*a)-1.)
        e=100*(f-y)
        penalties=j.mean(j.square(prior)) + j.mean(j.square(fit[:,11:]))
        return robust(e)+2*robust(e[:,1:]-e[:,:1])+.015*robust(r)+.002*penalties

    @jax.jit
    def update(w,st,h,prep,p,y,mode):
        val,grad=jax.value_and_grad(loss)(w,h,prep,p,y,mode)
        delta,st=tx.update(grad,st,w)
        return optax.apply_updates(w,delta),st,val,optax.global_norm(grad)

    for split in ("train","train_constant"):
        models=[m for m in args.models if family(m)==group and (split=="train" or m=="full")]
        if not models or (split=="train_constant" and args.skip_constant):
            continue
        h,p,y=data(split)
        prep=prepare(h)
        for name in models:
            for seed in args.seed:
                stem=f"{name if split=='train' else 'constant'}_{seed}"
                path=WEIGHTS/(stem+".msgpack")
                if path.exists() and not args.replace:
                    print("Kept existing",stem,flush=True)
                    continue
                w=init(jax.random.key(seed),h[:1])
                st=tx.init(w)
                count=sum(a.size for a in jax.tree.leaves(w))
                rng=np.random.default_rng(seed)
                start=time.monotonic()
                log=[]
                print("START",stem,count,flush=True)
                for i in range(STEPS):
                    ix=rng.integers(len(h),size=BATCH)
                    w,st,val,norm=update(w,st,h[ix],tuple(a[ix] for a in prep),
                        p[ix%len(p)],y[ix%len(p)],j.asarray(code(name)))
                    log.append((val,norm))
                    if i+1 in (1,10,100,200,300,400):
                        print(stem,i+1,float(val),float(norm),round(time.monotonic()-start,2),flush=True)
                        assert np.isfinite(float(val)+float(norm))
                log=np.asarray(jax.device_get(log))
                assert np.isfinite(log).all() and log[:,1].max()>0
                buf=serialization.to_bytes(w)
                np.savez(WEIGHTS/(stem+".npz"),sha=hashlib.sha256(buf).hexdigest(),trace=log,
                         params=count,seconds=time.monotonic()-start)
                path.write_bytes(buf)


def family(m):
    return m if m in ("gru","naid","basis") else "query"


def code(m):
    return {"noinfo":1,"nores":2,"noadapt":3}.get(m,0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train",action="store_true")
    action.add_argument("--freeze",action="store_true")
    parser.add_argument("--seed",type=int,nargs="+",default=list(SEEDS),choices=SEEDS)
    parser.add_argument("--models",nargs="+",default=list(MODELS),choices=(*MODELS,"basis"))
    parser.add_argument("--skip-constant",action="store_true")
    parser.add_argument("--replace",action="store_true")
    parser.add_argument("--wait-seconds",type=int,default=0)
    args=parser.parse_args()
    assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    print(jax.devices(),flush=True)
    if args.train:
        for group in ("query","gru","naid","basis"):
            if any(family(m)==group for m in args.models):
                train(args,group)
    else:
        from mm_freeze import freeze
        freeze(args)
