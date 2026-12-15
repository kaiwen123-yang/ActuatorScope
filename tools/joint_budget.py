"""AS-010JB. Same frozen prior, different iteration counts. No model selection."""
import argparse
import hashlib
import numpy as np
import jax
import jax.numpy as j
from scipy.io import loadmat
from joint_id import data, OUT, SEEDS
import joint_dynamics as dyn
import causal_kernel as ck

LEVELS = (0,1,2,6)


def solve(z,h,p):
    def run(t):
        state = dyn.refine(z,h,t) if t else z
        f,latent = dyn.estimate(state,h,p)
        return f,latent
    return jax.tree.map(lambda *a:j.stack(a),*(run(t) for t in (0,1,6)))


def predict(replay):
    hist, plans, ref = data(False)
    p = np.tile(plans, (2,1,1))
    run = jax.jit(jax.vmap(solve))
    items = []
    for seed in (0,*SEEDS):
        model = "refine" if seed else "gray"
        with np.load(OUT/f"{model}_{seed}.npz") as saved:
            z = saved["prior"].copy()
            original = saved["qhat"].copy()
            original_latent = saved["estimate"].copy()
        chunks = [run(z[t:t+128],hist[t:t+128],p[t:t+128]) for t in range(0,len(z),128)]
        vals, state = [np.concatenate([np.asarray(x) for x in arrays]) for arrays in zip(*chunks)]
        for k,t in enumerate(LEVELS):
            f = original if t==2 else vals[:,k-(t==6)].reshape(original.shape)
            lat = original_latent if t==2 else state[:,k-(t==6)].reshape(original_latent.shape)
            assert np.isfinite(f).all() and np.isfinite(lat).all()
            choice = ck.rms(f.astype(float)-ref[None,:,:1]).argmin(-1)
            digest = hashlib.sha256(f.tobytes()+lat.tobytes()+choice.astype("<i8").tobytes()).hexdigest()
            path = OUT/f"iterations_{seed}_{t}.npz"
            if replay or path.exists():
                with np.load(path) as old:
                    assert str(old["sha"]) == digest, (model,seed,t)
                    np.testing.assert_array_equal(choice,old["choice"])
            else:
                np.savez(path,choice=choice,sha=digest)
            items.append((model,seed,t,digest,f,lat,choice))
    receipts = [dict(model=m,seed=s,iters=t,sha256=d) for m,s,t,d,*_ in items]
    print("Iteration receipt",hashlib.sha256("".join(a["sha256"] for a in receipts).encode()).hexdigest())
    if not replay:
        ck.write_rows("joint_budget_lock.csv", receipts)
    return items,ref


def score(items,ref):
    y = loadmat(ck.LOCAL/"factorial/labels.mat",variable_names=["q"])["q"].transpose(1,2,0)
    meta = ck.read_rows("factorial_manifest.csv")
    assert all(ck.digest(a.T)==r["q_sha256"] for a,r in zip(y,meta))
    assert len(set(r["parent_id"] for r in meta)) == 48
    ids = np.array([r["parent_id"] for r in meta]).reshape(48,48)
    assert (ids == ids[:,:1]).all()
    theta = np.asarray([[float(r[k]) for k in ("ratio","friction_scale","hz")] for r in meta])
    actual = 1000*ck.rms(y.astype(float)-ref[:,:1])
    rows = []
    values = {}
    for m,s,t,d,f,lat,c in items:
        for ix,view in enumerate(("nominal","stress")):
            err = 1000*ck.rms(f[ix].astype(float)-y).mean(1)
            regret = actual[np.arange(2304),c[ix]]-actual.min(1)
            diff = abs(lat[ix,:,5:]-theta)
            vals = np.column_stack([err,regret,diff]).reshape(48,48,5).mean(1)
            values.setdefault((m,t,view),[]).append(vals)
    draws = np.random.default_rng(92026).integers(48,size=(2000,48))
    for (m,t,view),samples in values.items():
        means = np.mean(samples,axis=0)
        same = means-np.mean(values["gray",t,view],axis=0)
        fixed = means-np.mean(values[m,2,view],axis=0)
        for k,field in enumerate(("q_all_mrad","regret_mrad","ratio_mae","friction_mae","hz_mae")):
            row = dict(model=m,iterations=t,view=view,metric=field,parents=48,mean=means[:,k].mean())
            for name,x in (("vs_gray",same),("vs_two",fixed)):
                row[name] = x[:,k].mean()
                row[name+"_lo"], row[name+"_hi"] = np.quantile(x[draws,k].mean(1),[.025,.975])
            rows.append(row)
    ck.write_rows("joint_budget.csv",rows)
    print("PASS",len(rows),"iteration summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score",action="store_true")
    args = parser.parse_args()
    items, ref = predict(args.score)
    if args.score:
        score(items,ref)
