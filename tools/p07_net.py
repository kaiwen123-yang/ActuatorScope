"""AS-P07T. Shared differentiable observer and closed-loop decision training.
Only the existing proportional controller training fold is read here.
"""
import argparse
from hashlib import sha256
import time

from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax
from scipy.io import loadmat

import causal_kernel as ck
import feedback_predict as prop
import mm_physics as dyn
import mm_train as mm
import orth_train as old
from orth_loss import costs

ROOT = ck.LOCAL/"p07"
WEIGHTS = ROOT/"models"
MODELS = ("full", "nosoft", "hard", "nogap", "plain", "gru", "naid")
SEEDS = (5101, 5102, 5103)


def parameters(name):
    # 0 = unrestricted, 1 = hard one-direction protection, 2 = soft.
    return (0 if name in ("plain", "nosoft") else 1 if name == "hard" else 2,
            0. if name in ("plain", "nogap") else .2)


def shrink(r, J, precision, confidence, mode):
    """Residualize against state, inertia and current loop in the learned metric."""
    w = precision * jax.lax.rsqrt(1.+(r/3.)**2)
    B = J*j.sqrt(w[:, None])
    nuisance = B[:, [0,1,2,3,4,5,6,7,8,10]]
    nuisance = nuisance*jax.lax.rsqrt(j.sum(nuisance**2, axis=0)+1e-8)
    Y = B[:, [9,11,12,13,14]]
    L = nuisance.T@nuisance + 1.e-4*j.eye(10)
    Y = Y - nuisance@j.linalg.solve(L, nuisance.T@Y)
    c = Y[:, 0]@Y[:, 1:]
    norm2 = c@c
    # A zero cross term has no protected direction.
    direction = j.outer(c, c)/j.maximum(norm2, 1.e-14)
    coupling = norm2/(norm2 + 1.e-4)
    alpha = j.where(mode == 2, .60*confidence[9]*coupling, (mode == 1)*1.)
    return j.eye(4)-alpha*direction, alpha, norm2


def network(group):
    init, _ = old.network(group)
    _, encode = old.joint_id.encoder(group)
    head = mm.AdaptiveHead()

    def one(z, r, J, confidence, out, target, strength, mode):
        center, packets, prior, damp = j.split(out, (15,27,42))
        center = j.tanh(center)*j.array([.25]*8+[0.,.4,.25]+[1.]*4)*(1.25-.5*confidence)
        prec = j.repeat(j.exp(1.25*j.tanh(packets)).reshape(6,1,2), 8, axis=1).reshape(96)
        Q, alpha, norm2 = shrink(r, J, prec, confidence, mode)
        A = J.at[:,11:].set(J[:,11:]@Q)
        # Solve for the auxiliary residual vector beta. Physical coefficient is Q beta.
        reg = .5*j.exp(1.4*(.5-confidence)+1.6*j.tanh(prior))
        damping = .75*j.exp(.7*(.5-confidence)+1.6*j.tanh(damp))
        merged = (reg*center+strength*target)/(reg+strength)
        fit = dyn.solve(z, r, A, merged, prec, reg+strength, damping, j.ones(15))
        b = Q@fit[11:]
        b = b/j.maximum(1., j.max(j.abs(b))/1.5)
        return fit.at[11:].set(b), center, j.stack([alpha, norm2, confidence[9]])

    def infer(w, h, prep, cal, mode):
        z, r, J, _, unique, total = prep
        obs, precision = cal[:, :3], cal[:, 3:]
        D = j.pad(precision, ((0,0), (8,4)))
        target = j.pad(obs, ((0,0), (8,4)))
        L, I = j.log1p(j.expm1(unique)+D), j.log1p(j.expm1(total)+D)
        conf = 1.-j.exp(-L)
        context = z.at[:,8:11].add((obs-z[:,8:11])*precision/(1.+precision))
        out = head.apply(w[1], encode(w[0],h), context, r, conf, L, I, j.asarray(0))
        return jax.vmap(one, in_axes=(0,0,0,0,0,0,0,None))(z,r,J,conf,out,target,D,mode)
    return init, infer


def risk(pred, truth, reference):
    """Centered costs equal the pairwise gaps up to a common scale."""
    a, b = costs(pred, reference), costs(truth, reference)
    err = a-b
    centered = err-j.mean(err, axis=1, keepdims=True)
    gap = b-b.min(1,keepdims=True)
    # Penalize assigning probability to a costly action. A tiny margin has tiny cost.
    prob = jax.nn.softmax(-a/.50, axis=1)
    regret = j.mean(j.sum(prob*gap, axis=1))
    return j.mean(j.sqrt(1.+centered**2)-1.) + .5*regret


def data():
    h, _, _ = mm.data("train")
    ref = loadmat(mm.BASE/"train_inputs.mat", variable_names=["plan"])["plan"][:,:,0].T.copy()
    y = loadmat(old.BASE/"feedback_train.mat", variable_names=["q"])["q"].transpose(1,2,0)
    rows = [r for r in ck.read_rows("feedback_manifest.csv") if r["split"]=="train"]
    assert y.shape == (768,5,200) and ref.shape == (768,200) and len(rows)==len(y)
    for i, row in enumerate(rows):
        assert int(row["local_column"]) == i+1
        assert ck.digest(ref[i]) == row["reference_sha256"]
        assert ck.digest(y[i].T) == row["q_sha256"]
    return h, ref.astype("f"), y.astype("f")


def calibrations(split, policy):
    n = 192 if split=="train" else 256
    if policy=="zero":
        return np.zeros((n*8,6),"f"), np.full((2,n*4),-1,int)
    with np.load(ROOT/f"{split}_cal.npz") as a:
        c, ids = a[policy], a[policy+"_ids"]
    assert c.shape==(2,n,6) and ids.shape==(2,n)
    assert np.isfinite(c).all() and (c[...,3:]>=0).all() and ((ids>=0)&(ids<4)).all()
    return c.reshape(-1,6).repeat(4,axis=0).astype("f"), ids.repeat(4,axis=1).astype(int)


def train(group, names, seeds, h, prep, ref, y, cal):
    init, infer = network(group)
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5,1e-4,20,mm.STEPS,5e-6),weight_decay=1e-4))

    def loss(w, h, pre, cal, mode, coef, ref, y):
        z, center, info = infer(w,h,pre,cal,mode)
        def simulate(z,h,ref):
            pred = prop.feedback(z,h,ref,j.asarray(prop.GAINS))[0]
            return pred, dyn.residual(z,h)
        pred, hist = jax.vmap(simulate)(z,h,ref)
        err = 100.*(pred-y)
        rho = lambda x: j.mean(j.sqrt(1.+x*x)-1.)
        pos = rho(err)+2.*rho(err-err[:,1:2])+.015*rho(hist)+.002*(j.mean(center**2)+j.mean(z[:,11:]**2))
        extra = risk(pred,y,ref)
        return pos+coef*extra, (pos, extra, j.mean(info[:,0]))

    @jax.jit
    def step(w, state, *args):
        (value, aux), grad = jax.value_and_grad(loss,has_aux=True)(w,*args)
        u, state = opt.update(grad,state,w)
        return optax.apply_updates(w,u), state, j.stack([value,*aux,optax.global_norm(grad)])

    for name in names:
        mode, coef = parameters(name)
        for seed in seeds:
            file = WEIGHTS/f"{name}_{seed}"
            if file.with_suffix(".msgpack").exists():
                read_model(name,seed)
                continue
            start = time.monotonic()
            w = init(jax.random.key(seed),h[:1])
            state = opt.init(w)
            count = sum(a.size for a in jax.tree.leaves(w))
            rng = np.random.default_rng(seed)
            trace, indices = [], []
            print("start",name,seed,count,flush=True)
            for i in range(mm.STEPS):
                ix = rng.integers(len(h),size=mm.BATCH)
                cid = ix%len(y)
                enabled = rng.permutation(mm.BATCH)<mm.BATCH//2
                indices.append(np.stack((ix,enabled),axis=-1))
                w,state,line = step(w,state,h[ix],tuple(a[ix] for a in prep),
                    cal[ix]*enabled[:,None],j.asarray(mode),j.float32(coef),ref[cid],y[cid])
                trace.append(line)
                if i+1 in (1,100,400):
                    print(name,seed,i+1,np.asarray(line),round(time.monotonic()-start,1),flush=True)
                    assert np.isfinite(np.asarray(line)).all()
            trace = np.asarray(jax.device_get(trace))
            assert trace.shape==(400,5) and np.isfinite(trace).all() and trace[:,-1].max()>0
            blob = serialization.to_bytes(w)
            np.savez(file.with_suffix(".npz"),trace=trace,params=count,seconds=time.monotonic()-start,
                     sha=sha256(blob).hexdigest(),sample=sha256(np.asarray(indices,"<i8").tobytes()).hexdigest(),
                     cal=ck.digest(cal))
            file.with_suffix(".msgpack").write_bytes(blob)


def read_model(name, seed):
    file = WEIGHTS/f"{name}_{seed}"
    buf = file.with_suffix(".msgpack").read_bytes()
    with np.load(file.with_suffix(".npz")) as a:
        trace = a["trace"]
        assert str(a["sha"])==sha256(buf).hexdigest() and trace.shape==(400,5) and np.isfinite(trace).all()
        row = dict(model=name,seed=seed,params=int(a["params"]),updates=len(trace),batch=16,
                   first=float(trace[0,0]),last50=float(trace[-50:,0].mean()),alpha=float(trace[:,3].mean()),
                   max_norm=float(trace[:,-1].max()),seconds=float(a["seconds"]),sample_sha=str(a["sample"]),
                   cal_sha=str(a["cal"]),weights_sha=str(a["sha"]))
    return buf,row


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",default=list(MODELS),choices=MODELS)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS),choices=SEEDS)
    p.add_argument("--wait",type=int,default=0)
    a = p.parse_args()
    assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    h,ref,y = data()
    prep = mm.prepare(h)
    end = time.monotonic()+a.wait
    while not (ROOT/"train_cal.npz").exists() and time.monotonic()<end:
        time.sleep(2)
    cal,_ = calibrations("train","value")
    for g in ("query","gru","naid"):
        models = [m for m in a.models if old.family(m)==g]
        if models:
            train(g,models,a.seeds,h,prep,ref,y,cal)
    if set(a.models)==set(MODELS) and set(a.seeds)==set(SEEDS):
        rows = [read_model(m,s)[1] for m in MODELS for s in SEEDS]
        assert all(row["cal_sha"]==ck.digest(cal) for row in rows)
        assert all(len({r["sample_sha"] for r in rows if r["seed"]==s})==1 for s in SEEDS)
        ck.write_rows("p07_training.csv",rows)
