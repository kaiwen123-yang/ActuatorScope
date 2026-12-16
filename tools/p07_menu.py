"""AS-P07M. Post-score only. Replay four probe suffixes under frozen observers.

These are counterfactual diagnostics with access to every simulated calibration,
not new eligible policies. Never change any forecast or fit a model here.
"""
from flax import serialization
import numpy as np
import jax
import jax.numpy as jnp
from scipy.io import loadmat
import p07_net as tr
import p07_freeze as fr
import p07_score as score
from orth_active import calibrate


def main():
    assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
    assert (score.OUT/"p07_verdict.csv").is_file()
    h,ref = fr.inputs()
    rows = score.csv_rows(score.OUT/"p07_manifest.csv")
    truth,mu = score.load_truth(rows,ref[:1024].astype(float))
    cost = 1000*score.rms(truth-ref[:1024,None,None])
    gap = cost-cost.min(-1,keepdims=True)
    raw = loadmat(tr.ROOT/"confirm_probes.mat",variable_names=["past","stress"])
    data = np.stack([raw[k][:,:6].transpose(2,3,0,1) for k in ("past","stress")])
    assert data.shape==(2,256,4,240,6)
    cal,_ = fr.batches(jax.jit(jax.vmap(calibrate)),data.reshape(-1,240,6))
    cube = cal.reshape(2,256,4,6)
    tag = {}
    # Overlapping choices must use the original estimates exactly. Fill only cells
    # unseen by all four frozen policies from this diagnostic replay.
    known = np.zeros((2,256,4),bool)
    max_drift = 0.
    i,v = np.arange(256)[None,:],np.arange(2)[:,None]
    with np.load(tr.ROOT/"confirm_cal.npz") as store:
        for p in ("value","fixed","random","info"):
            ids = tag[p] = store[p+"_ids"]
            actual = store[p]
            mask = known[v,i,ids]
            current = cube[v,i,ids]
            np.testing.assert_array_equal(actual[mask],current[mask])
            max_drift = max(max_drift,float(abs(actual-current).max()))
            cube[v,i,ids] = actual
            known[v,i,ids] = True
    print("covered",known.sum(),"max replay change",max_drift,flush=True)
    prep = tr.mm.prepare(h)
    fore = jax.jit(jax.vmap(fr.loop))
    gray = jax.jit(jax.vmap(fr.calibrated_gray))
    init, infer = tr.network("query")
    template = init(jax.random.key(0),h[:1])
    solve = jax.jit(infer)
    records,summary = [],[]
    original = score.csv_rows(score.OUT/"p07_score.csv")
    for m in ("wide2","full"):
        seeds = (0,) if m=="wide2" else tr.SEEDS
        bank = []
        for s in seeds:
            if s:
                params = serialization.from_bytes(template,tr.read_model(m,s)[0])
            cells = []
            for k in range(4):
                c = cube[:,:,k].reshape(-1,6).repeat(4,axis=0)
                if s:
                    def estimate(a,b,*x):
                        return (solve(params,a,x,b,jnp.asarray(2))[0],)
                    z, = fr.batches(estimate,h,c,*prep)
                else:
                    z,_ = fr.batches(gray,prep[0],h,c)
                y,est,_ = fr.batches(fore,z,h,ref)
                pick = score.rms(y.astype(float)-ref[:,None,None]).argmin(-1).reshape(2,1024,2)
                loss = np.take_along_axis(gap[None],pick[...,None],axis=-1)[...,0].mean(-1)
                err = abs(est[:,6].reshape(2,1024)-mu)
                for p,ids in tag.items():
                    mask = ids.repeat(4,axis=1)==k
                    with np.load(fr.DEST/f"{p}_{m}_{s}.npz") as base:
                        np.testing.assert_array_equal(pick[mask],base["choice"][mask])
                cells.append(np.stack([loss,err],-1).reshape(2,256,4,2).mean(2))
            bank.append(cells)
            print(m,s,flush=True)
        # One decision per parent-source, shared by four histories and both controllers.
        a = np.moveaxis(np.mean(bank,0),0,2)
        for j,view in enumerate(score.VIEWS):
            for group in ("seen","novel"):
                keep = np.tile(np.arange(4)>=2,64)==(group=="novel")
                regrets,errors = a[j,keep,:,0],a[j,keep,:,1]
                choices = {p:ids[j,keep] for p,ids in tag.items()}
                choices.update({f"probe{k}":np.full(keep.sum(),k) for k in range(4)})
                choices["hindsight_cost"] = regrets.argmin(1)
                if group=="seen":
                    choices["hindsight_mu"] = errors.argmin(1)
                for p,ids in choices.items():
                    take = (np.arange(len(ids)),ids)
                    selected = regrets[take]
                    if p in tag:
                        row, = [r for r in original if (r["policy"],r["model"],r["group"],r["view"],r["controller"])==
                                (p,m,group,view,"equal")]
                        np.testing.assert_allclose(selected.mean(),float(row["regret"]),atol=1e-9)
                        np.testing.assert_allclose(errors[take].mean(),float(row["friction_mae"]),atol=1e-7)
                    summary.append(dict(model=m,view=view,group=group,selector=p,parents=64,groups=len(ids),
                        regret=selected.mean(),mu_seen=errors[take].mean() if group=="seen" else "",
                        room=(selected-regrets.min(1)).mean(),above_best=int((selected>regrets.min(1)+1e-7).sum()),
                        sensitive=int((np.ptp(regrets,1)>1e-7).sum()),max_calibration_drift=max_drift,
                        reused_cells=int(known.sum())))
                for r,g in enumerate(np.flatnonzero(keep)):
                    origin = rows[g*4]
                    records.append(dict(model=m,view=view,group=group,parent_id=origin["parent_id"],
                        source=origin["source"],**{p:int(choices[p][r]) for p in tag},
                        **{f"regret{k}":regrets[r,k] for k in range(4)},
                        **{f"mu{k}":errors[r,k] if group=="seen" else "" for k in range(4)}))
    tr.ck.write_rows("p07_menu.csv",summary)
    tr.ck.write_rows("p07_menu_groups.csv",records)

if __name__=="__main__":
    main()
