"""AS-P07F. Freeze closed-loop predictions on new inputs without loading labels."""
import argparse
from hashlib import sha256
import time

from flax import serialization
import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat

import mm_physics as dyn
import p07_net as tr
from mm_freeze import batches
from orth_freeze import calibrated_gray
from p07_score import issued

GAINS = np.array([0., .2, .4, .6, .85], "f")
POLICIES = ("zero", "value", "fixed", "random", "info")
DEST = tr.ROOT/"pred"


def inputs():
    x = loadmat(tr.ROOT/"confirm_inputs.mat", variable_names=["past","stress","ref"])
    rows = tr.ck.read_rows("p07_manifest.csv")
    assert len(rows)==1024
    for i,row in enumerate(rows):
        assert int(row["local_column"])==i+1
        for k in ("past","stress","ref"):
            assert tr.ck.digest(x[k][...,i]) == row[("reference" if k=="ref" else k)+"_sha256"]
    h = np.concatenate([x[k][-120:,:6].transpose(2,0,1) for k in ("past","stress")])
    ref = np.tile(x["ref"].T,(2,1))
    assert h.shape==(2048,120,6) and ref.shape==(2048,200)
    return h.astype("f"),ref.astype("f")


def loop(z,h,ref,gains=GAINS):
    _, start, matrix, theta = dyn.history(z,h)
    a,v,q,w,_,sensor,_,outer,mem = start
    gap = dyn.loads(a,v,q,w,mem,theta[1],z[11:])[1]
    state = j.concatenate((j.stack([q,w,sensor,outer,160*(a-q)+.28*(v-w)-gap]),theta))

    def branch(pi,k):
        def advance(carry,inputs):
            x,pending,memory = carry
            t,r = inputs
            update = t%17==0
            e = r-x[2]
            stored = j.where(pi,memory+e,e)
            feedback = j.where(pi,e+.075*stored,e+.55*(e-memory))
            val = j.where(update,r+k*feedback,pending)
            nxt = dyn.step(x,pending,matrix,theta[1],z[11:])
            return (nxt,val,j.where(update,stored,memory)),(nxt[2],val)
        init = (start,h[-1,0],j.asarray(0.,dtype=h.dtype))
        return jax.lax.scan(advance,init,(j.arange(200),ref))[1]

    branches = jax.vmap(jax.vmap(branch,in_axes=(None,0)),in_axes=(0,None))
    y,u = branches(j.array([True,False]),j.asarray(gains))
    return y,state,u


def freeze(wait):
    DEST.mkdir(exist_ok=True,parents=True)
    h,ref = inputs()
    prep = tr.mm.prepare(h)
    cal = {p:tr.calibrations("confirm",p) for p in POLICIES}
    gray = jax.jit(jax.vmap(calibrated_gray))
    simulate = jax.jit(jax.vmap(loop))
    reverse = jax.jit(jax.vmap(lambda z,h,r:loop(z,h,r,GAINS[::-1])[0]))
    records = []
    def save(name,seed,p,z,alpha,weight=""):
        y,est,u = batches(simulate,z,h,ref)
        assert y.shape==u.shape==(2048,2,5,200) and est.shape==(2048,8)
        tick = np.arange(200)//17*17
        np.testing.assert_array_equal(u,u[...,tick])
        np.testing.assert_array_equal(y[:,0,0],y[:,1,0])
        assert np.all(y[...,0]==y[:,0:1,0:1,0])
        reissue = issued(y.astype(float),ref.astype(float),est[:,0].astype(float))
        discrepancy = float(abs(reissue-u[...,::17]).max())
        sl = np.arange(0,len(y),16)
        fake = ref[sl].copy()
        fake[:,np.arange(200)%17!=0] += .125
        changed = np.asarray(reverse(z[sl],h[sl],fake))
        max_change = float(abs(changed-y[sl,:,::-1]).max())
        assert discrepancy<2e-6 and max_change<2e-6,(discrepancy,max_change)
        choices = tr.ck.rms(y.astype(float)-ref[:,None,None,:]).argmin(-1)
        vals = dict(qhat=y.reshape(2,1024,2,5,200),estimate=est.reshape(2,1024,8),
                    choice=choices.reshape(2,1024,2),probe=cal[p][1],z=z)
        assert all(np.isfinite(a).all() for a in vals.values())
        path = DEST/f"{p}_{name}_{seed}.npz"
        if path.exists():
            with np.load(path) as cache:
                for k,a in vals.items():
                    np.testing.assert_array_equal(cache[k],a)
        else:
            np.savez(path,**vals)
        records.append(dict(policy=p,model=name,seed=seed,n=len(y),choices=choices.size,
                            min_alpha=alpha.min(),mean_alpha=alpha.mean(),max_alpha=alpha.max(),
                            clock_error_rad=discrepancy,permutation_error_rad=max_change,
                            weight_sha=weight,latent_sha=sha256(z.astype("<f4").tobytes()).hexdigest(),
                            qhat_sha=sha256(y.astype("<f4").tobytes()).hexdigest(),
                            choice_sha=sha256(choices.astype("<i8").tobytes()).hexdigest()))
        print(p,name,seed,max_change,discrepancy,flush=True)

    for p,(c,_) in cal.items():
        two,six = batches(gray,prep[0],h,c)
        save("wide2",0,p,two,np.zeros(len(h)))
        if p in ("zero","value"):
            save("wide6",0,p,six,np.zeros(len(h)))
    deadline = time.monotonic()+wait
    for group in ("query","gru","naid"):
        init, infer = tr.network(group)
        template = init(jax.random.key(0),h[:1])
        fn = jax.jit(infer)
        for model in tr.MODELS:
            if tr.old.family(model)!=group:
                continue
            mode = j.asarray(tr.parameters(model)[0])
            for s in tr.SEEDS:
                while not (tr.WEIGHTS/f"{model}_{s}.msgpack").exists():
                    if time.monotonic()>deadline:
                        raise TimeoutError((model,s))
                    time.sleep(2)
                buf,row = tr.read_model(model,s)
                weights = serialization.from_bytes(template,buf)
                def solve(h,c,*pre):
                    z,_,diagnostic = fn(weights,h,pre,c,mode)
                    return z,diagnostic
                for p in (POLICIES if model=="full" else POLICIES[:2]):
                    z,diag = batches(solve,h,cal[p][0],*prep)
                    assert np.isfinite(diag).all()
                    save(model,s,p,z,diag[:,0],row["weights_sha"])
    assert len(records)==58
    tr.ck.write_rows("p07_predictions.csv",records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",type=int,default=0)
    assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
    freeze(parser.parse_args().wait)
