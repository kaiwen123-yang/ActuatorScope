"""AS-009JT. Train the state/parameter observer only on the old 192 parents."""
import argparse
import hashlib
import time

import flax.linen as nn
from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax
from scipy.io import loadmat

import causal_kernel as ck
import joint_dynamics as dyn
import matched_axis as baseline

OUT = ck.LOCAL / "joint"
SEEDS = (5101, 5102, 5103)
MODELS = ("prior", "joint", "refine", "gru", "naid")
BATCH = 16
STEPS = 400


def data(train):
    if train:
        raw = loadmat(ck.RAW / "train/signals.mat", variable_names=["past","stress"])
        plans, target = baseline.training_pair(True)
    else:
        raw = loadmat(ck.LOCAL / "factorial/inputs.mat", variable_names=["past","stress","plan"])
        plans = raw["plan"].transpose(1,2,0)
        target = None
    rows = ck.read_rows("continuous_manifest.csv" if train else "factorial_manifest.csv")
    rows = [r for r in rows if not train or r["split"]=="train"]
    assert len(rows)==(768 if train else 2304)
    for k,r in enumerate(rows):
        assert int(r["local_column"])==k+1
        for key in ("past","stress"):
            assert ck.digest(raw[key][:,:,k])==r[key+"_sha256"]
        if not train:
            assert ck.digest(plans[k].T)==r["plan_sha256"]
    signals = np.concatenate([raw[a][-120:,:6].transpose(2,0,1) for a in ("past","stress")])
    assert signals.shape == (2*len(rows),120,6)
    held = plans[..., (np.arange(200)//17)*17].astype("f")
    return signals, held, (target.astype("f") if train else plans.astype(float))


def normalized(h):
    u,q,v,a,r,i = j.moveaxis(h,-1,0)
    anchor = h[:,72:73,1]
    return j.stack([(u-anchor)/.35,(q-anchor)/.1,v/8,a/.006,r,i/4,(u-q)/.35],-1)


class QueryObserver(nn.Module):
    """Separate slow/fast queries. The short stream keeps the original packet clock."""
    @nn.compact
    def __call__(self, h):
        d = 64
        f = normalized(h)
        n = len(f)
        # Coarse tokens span the entire history; fine tokens see the last 48 ticks.
        spans = f.reshape(n,12,10,7)
        coarse = nn.Dense(d)(j.concatenate((spans.mean(2), spans.max(2), spans.min(2)), -1))
        fine = nn.Dense(d)(f[:, -48:])
        coarse += self.param("slow_pos",nn.initializers.normal(.02),(12,d))
        fine += self.param("fast_pos",nn.initializers.normal(.02),(48,d))
        # Age is expressed in ms. No access to a future command, reference or label.
        tick = j.arange(48)[None,:] - 1000*h[:, -48:,3]
        clock = j.stack([j.sin(tick/4),j.cos(tick/4),tick/48,1-h[:, -48:,4]],-1)
        fine += nn.Dense(d)(clock)
        tokens = j.concatenate([coarse, fine],1)
        t = nn.LayerNorm()(tokens)
        tokens += nn.MultiHeadDotProductAttention(num_heads=4)(t)
        queries = self.param("physical_queries",nn.initializers.normal(.15),(5,d))
        z = j.broadcast_to(queries,(n,5,d))
        # Mechanical, current/controller and bristle states; load/friction and PI queries.
        for layer in range(2):
            q = nn.LayerNorm()(z)
            kv = nn.LayerNorm()(tokens)
            mix = nn.MultiHeadDotProductAttention(num_heads=4)(q,kv)
            z += jax.nn.sigmoid(nn.Dense(d)(q))*mix
            z += nn.MultiHeadDotProductAttention(num_heads=4)(nn.LayerNorm()(z))
            z += nn.Dense(d)(nn.gelu(nn.Dense(128)(nn.LayerNorm()(z))))
        z = nn.LayerNorm()(z)
        def head(k, size):
            return nn.Dense(size,kernel_init=nn.initializers.normal(.015))(z[:,k])
        mechanical = head(0,4)
        control = head(1,3)
        return j.concatenate((mechanical, control[:,:2],head(2,1),control[:,2:],
                              head(3,2),head(4,1)),1)


class Recurrent(nn.Module):
    @nn.compact
    def __call__(self, h):
        z = nn.RNN(nn.GRUCell(features=64))(normalized(h))
        return nn.Dense(dyn.D,kernel_init=nn.initializers.normal(.015))(z[:,-1])


def encoder(name):
    if name != "naid":
        net = Recurrent() if name=="gru" else QueryObserver()
        return net.init, net.apply
    net = baseline.official()
    head = nn.Dense(dyn.D,kernel_init=nn.initializers.normal(.015))
    def init(key,h):
        k1,k2 = jax.random.split(key)
        return net.init(k1,j.zeros((1,8*105)),j.zeros((1,105))), head.init(k2,j.zeros((1,192)))
    def apply(weights,h):
        f = normalized(h)
        # The last sample is the current token, the 119 older samples are left padded by one.
        hist = j.pad(f[:,:-1],((0,0),(1,0),(0,0))).reshape(len(h),-1)
        cur = j.pad(f[:,-1],((0,0),(98,0)))
        _, aux = net.apply(weights[0], hist, cur, training=False,
                           capture_intermediates=lambda module, _: module.name=="LayerNorm_0",
                           mutable=["intermediates"])
        seq = aux["intermediates"]["LayerNorm_0"]["__call__"][0]
        assert seq.shape==(len(h),9,192)
        return head.apply(weights[1],seq.mean(1))
    return init,apply


def solver(name):
    init,apply = encoder(name)
    def run(weights, h, plans, mode):
        z0 = j.tanh(apply(weights,h))
        z0 = z0.at[:,8:].set(j.where(mode==0,0.,z0[:,8:]))
        z0 = j.where(mode==3, j.zeros_like(z0), z0)
        opt = lambda z: jax.vmap(dyn.refine)(z,h)
        z = jax.lax.cond(mode>=2, opt, lambda z:z,z0)
        prediction, state = jax.vmap(dyn.estimate)(z,h,plans)
        return prediction, state, z, z0
    return init,run


def code(name):
    return {"prior":0,"joint":1,"refine":2,"gray":3,"gru":2,"naid":2}[name]


def train(args, group):
    h,p,y = data(True)
    init,run = solver(group)
    tx = optax.chain(optax.clip_by_global_norm(1.),optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5,1e-4,20,STEPS,5e-6),weight_decay=.0001))

    def cost(w,h,p,y,mode):
        pred,_,z,z0 = run(w,h,p,mode)
        robust = lambda x:j.mean(j.sqrt(1.+x*x)-1.)
        err = (pred-y)*100
        # Distinct arrived observations only. No supervision on true latent states.
        hist = jax.vmap(dyn.residual)(z,h)
        return (robust(err)+2*robust(err[:,1:]-err[:,:1]) +
                .015*robust(hist)+.002*j.mean(z0*z0))

    @jax.jit
    def update(w,st,h,p,y,mode):
        value,g = jax.value_and_grad(cost)(w,h,p,y,mode)
        delta,st = tx.update(g,st,w)
        return optax.apply_updates(w,delta),st,value,optax.global_norm(g)

    for name in args.models:
        if (name if name in ("naid","gru") else "query")!=group:
            continue
        for seed in args.seed:
            dest = OUT/f"{name}_{seed}"
            if dest.with_suffix(".msgpack").exists() and not args.replace:
                raise FileExistsError(dest)
            w = init(jax.random.key(seed), h[:1])
            st = tx.init(w)
            n = sum(a.size for a in jax.tree.leaves(w))
            print("START",name,seed,n,flush=True)
            rng = np.random.default_rng(seed)
            t0 = time.monotonic()
            log = []
            for step in range(10 if args.smoke else STEPS):
                ix = rng.integers(len(h),size=BATCH)
                w,st,val,norm = update(w,st,h[ix],p[ix%len(p)],y[ix%len(p)],j.asarray(code(name)))
                log.append((val,norm))
                if (step+1) in (1,10,50,100,200,300,STEPS):
                    print(name,seed,step+1,float(val),float(norm),round(time.monotonic()-t0,3),flush=True)
                    assert np.isfinite(float(val)+float(norm))
            log = np.asarray(jax.device_get(log))
            assert np.isfinite(log).all() and log[:,1].max()>0
            if args.smoke:
                continue
            b = serialization.to_bytes(w)
            np.savez(dest.with_suffix(".train.npz"),trace=log,params=n,seconds=time.monotonic()-t0,
                     sha=hashlib.sha256(b).hexdigest())
            dest.with_suffix(".msgpack").write_bytes(b)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",nargs="+",default=list(MODELS),choices=MODELS)
    parser.add_argument("--seed",type=int,nargs="+",default=list(SEEDS),choices=SEEDS)
    parser.add_argument("--replace",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--wait-seconds",type=int,default=0)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--train",action="store_true")
    g.add_argument("--freeze",action="store_true")
    args=parser.parse_args()
    assert jax.config.jax_default_matmul_precision=="highest"
    OUT.mkdir(parents=True,exist_ok=True)
    if args.train:
        for group in ("query","gru","naid"):
            if any((m if m in ("naid","gru") else "query")==group for m in args.models):
                train(args,group)
    else:
        from freeze_joint import freeze
        freeze(args)


if __name__=="__main__":
    main()
