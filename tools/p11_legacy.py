"""Frozen P07 two-step, original 80+11 features and release-encoder adapter on P11D."""
import csv
import hashlib
import time
import numpy as np
import jax
import jax.numpy as j
from flax import serialization

import p07_net as tr
import mm_physics as dyn
from p11_wide import rollout
from p11_family import ROOT, WORK, load, rms
from p11_tasks import table

SEEDS = (5101,5102,5103)


def predict(h,plan,gain):
    with (ROOT/"results/p07_training.csv").open(encoding="utf-8-sig") as f:
        old = {(r["model"],int(r["seed"])):r for r in csv.DictReader(f)}
    prep = tr.mm.prepare(h)
    batch_roll = jax.jit(jax.vmap(rollout))
    for name in ("full","gru","naid"):
        group = tr.old.family(name)
        init, infer = tr.network(group)
        compiled = jax.jit(infer)
        template = init(jax.random.key(0),h[:1])
        for seed in SEEDS:
            data, row = tr.read_model(name,seed)
            assert row["weights_sha"]==old[(name,seed)]["weights_sha"]
            w = serialization.from_bytes(template,data)
            for zero in ([False,True] if name=="full" else [False]):
                weights = w
                if zero:
                    # Exact existing adaptive head, no refitting. Blank the 11
                    # encoder outputs; keep all hand terms and all head weights.
                    blank = jax.tree_util.tree_map(j.zeros_like,w[0])
                    _,encode = tr.old.joint_id.encoder(group)
                    np.testing.assert_array_equal(encode(blank,h[:3]),np.zeros((3,11)))
                    weights = (blank,w[1])
                y = []
                t = time.monotonic()
                for i in range(0,len(h),128):
                    ix = slice(i,i+128)
                    fit,_,diag = compiled(weights,h[ix],tuple(x[ix] for x in prep),
                                      np.zeros((len(h[ix]),6),np.float32),j.asarray(tr.parameters(name)[0]))
                    y.append(np.asarray(batch_roll(fit,h[ix],plan[ix],gain[ix])))
                a = np.concatenate(y)
                assert np.isfinite(a).all() and np.all(a[:,:,0]==a[:,:1,0])
                label = "full80_masked" if zero else name
                print(label,seed,"finite",a.shape,round(time.monotonic()-t,3),flush=True)
                yield label, seed, row["weights_sha"], a


def main():
    jax.config.update("jax_default_matmul_precision","highest")
    d = load("validation")
    print(jax.__version__,jax.devices(),flush=True)
    out = list(predict(d["rx"][:,-120:,:6].astype("f"),d["plan"].astype("f"),d["gain"].astype("f")))
    assert len(out)==12
    with np.load(WORK/"validation_wide.npz") as f:
        out.append(("wide2",0,"NA",f["wide2"]))
    hashes = [hashlib.sha256(a.astype("<f4").tobytes()).hexdigest() for *_,a in out]
    with np.load(WORK/"validation.npz") as f:
        truth = f["labels"]
    ref = d["ref"][:,None]
    j = rms(truth-ref)
    rows,paired = [],[]
    for (name,seed,sha,y),qsha in zip(out,hashes):
        e = y-truth
        pick = rms(y-ref).argmin(1)
        cost = j[np.arange(len(j)),pick]
        xy = dict(position=rms(e).mean(1),effect=rms(e[:,1:]-e[:,:1]).mean(1),
                  tracking=cost,regret=cost-j.min(1))
        rows.append(dict(model=name,seed=seed,parents=128,histories=1024,
                         **{k:v.mean() for k,v in xy.items()},weights=sha,prediction=qsha))
        paired.append(xy)
    summary = []
    draws = np.random.default_rng(111217).integers(0,128,size=(10000,128))
    for method in ("full","full80_masked","gru","naid","wide2"):
        for metric in paired[0]:
            hist = np.mean([row[metric] for row,item in zip(paired,rows) if item["model"]==method],axis=0)
            diff = (hist-paired[-1][metric]).reshape(-1,8).mean(1)
            lo,hi = np.quantile(diff[draws].mean(1),[.025,.975])
            summary.append(dict(model=method,metric=metric,parents=128,mean_mrad=hist.mean(),
                                delta_vs_wide2_mrad=diff.mean(),lo=lo,hi=hi))
    table("legacy",rows)
    table("legacy_pairs",summary)


if __name__=="__main__":
    main()
