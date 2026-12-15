"""AS-010MA: ablate pre-GN priors on the previous factorial development set only."""
import hashlib
import os

import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat

import causal_kernel as ck
import joint_dynamics as dyn
from joint_id import data, OUT, SEEDS

# Zero standardized corrections, not physical state variables. Keep the same two GN iterations.
RESETS = {"full": (), "state_reset": tuple(range(8)), "param_reset": (8, 9, 10),
          "ratio_reset": (8,), "friction_reset": (9,), "hz_reset": (10,)}
FIELDS = ("q_mrad", "regret_mrad", "ratio_mae", "friction_mae", "hz_mae", "history_robust",
          "initial_ratio", "initial_ratio_mae")


def estimate(prior, h, p):
    z = dyn.refine(prior, h, 2)
    pred, state = dyn.estimate(z, h, p)
    residual = dyn.residual(z, h)
    return z, pred, state, j.mean(j.sqrt(1.+residual**2)-1.)


def main():
    assert jax.default_backend() == "cpu" and jax.config.jax_default_matmul_precision == "highest"
    assert len(os.sched_getaffinity(0)) <= 6
    h, plans, reference = data(False)
    plans = np.tile(plans, (2, 1, 1))
    y = loadmat(ck.LOCAL / "factorial/labels.mat", variable_names=["q"])["q"].transpose(1, 2, 0)
    metadata = ck.read_rows("factorial_manifest.csv")
    assert all(ck.digest(a.T) == r["q_sha256"] for a, r in zip(y, metadata))
    parent = np.array([r["parent_id"] for r in metadata]).reshape(48, 48)
    assert (parent == parent[:, :1]).all() and len(np.unique(parent)) == 48
    truth = np.array([[float(r[k]) for k in ("ratio", "friction_scale", "hz")] for r in metadata])
    costs = 1000*ck.rms(y.astype(float) - reference[:, :1])
    slices = {"all": np.ones(len(metadata), bool), "low_load": truth[:, 0] == .75,
              "high_load": truth[:, 0] == 1.2, "hz210": truth[:, 2] == 210,
              "hz_shift": truth[:, 2] != 210}
    run = jax.jit(jax.vmap(estimate))
    values, receipts = {}, []
    frozen = {r["model"]+"_"+r["seed"]: r for r in ck.read_rows("joint_training.csv")}
    for seed in (0, *SEEDS):
        source = f"refine_{seed}" if seed else "gray_0"
        with np.load(OUT / (source+".npz")) as saved:
            prior, z_ref, q_ref = saved["prior"], saved["z"], saved["qhat"]
        assert prior.shape == z_ref.shape == (4608, 11)
        assert hashlib.sha256(q_ref.astype("<f4").tobytes()).hexdigest() == frozen[source]["qhat_sha_f32"]
        for name, indexes in (RESETS.items() if seed else [("gray", ())]):
            z0 = prior.copy()
            z0[:, indexes] = 0
            if not seed:
                assert not z0.any()
            batches = [run(z0[i:i+128], h[i:i+128], plans[i:i+128]) for i in range(0, len(h), 128)]
            z, pred, state, hist = [np.concatenate([np.asarray(a) for a in pieces])
                                    for pieces in zip(*batches)]
            assert all(np.isfinite(a).all() for a in (z, pred, state, hist))
            q = pred.reshape(2, 2304, 9, 200)
            diff_z = float(abs(z-z_ref).max()) if not indexes else None
            diff_q = float(abs(q-q_ref).max()) if not indexes else None
            if not indexes:
                print(source, "vs saved", diff_z, diff_q, flush=True)
                # CPU and CUDA can follow different local GN paths. Report discrepancies
                # separately and compute all contrasts (including intact) on CPU.
                assert np.isfinite(diff_z+diff_q)
            receipt = hashlib.sha256(z0.tobytes()+z.tobytes()+q.tobytes()).hexdigest()
            receipts.append(dict(model=name, seed=seed,
                                 prior_input_sha256=hashlib.sha256(prior.tobytes()).hexdigest(),
                                 saved_z_sha256=hashlib.sha256(z_ref.tobytes()).hexdigest(),
                                 prior_z_q_sha256=receipt,
                                 saved_z_max_delta=diff_z, saved_q_max_delta_rad=diff_q,
                                 saved_q_rms_delta_rad=ck.rms((q-q_ref).ravel()) if not indexes else None,
                                 saved_q_gt_1e_minus4_count=int(np.sum(abs(q-q_ref).max((2,3))>1e-4)) if not indexes else None))
            for i, view in enumerate(("nominal", "stress")):
                error = 1000*ck.rms(q[i].astype(float)-y).mean(1)
                choice = ck.rms(q[i].astype(float)-reference[:, :1]).argmin(-1)
                regret = costs[np.arange(len(choice)), choice]-costs.min(1)
                param_error = abs(state.reshape(2, 2304, 8)[i, :, 5:] - truth)
                initial_ratio = .77 + .27*z0.reshape(2, 2304, 11)[i, :, 8].astype(float)
                all_vals = np.column_stack([error, regret, param_error, hist.reshape(2, -1)[i],
                                            initial_ratio, abs(initial_ratio-truth[:, 0])])
                for tag, mask in slices.items():
                    assert mask.sum() in (768, 1152, 1536, 2304)
                    block = all_vals[mask].reshape(48, -1, len(FIELDS)).mean(1)
                    values.setdefault((name, view, tag), []).append(block)
            print("computed", name, seed, flush=True)
    draws = np.random.default_rng(120610).integers(48, size=(3000, 48))
    summaries, per_seed = [], []
    for (name, view, tag), cases in values.items():
        block = np.mean(cases, 0)
        for j0, field in enumerate(FIELDS):
            key = dict(model=name, view=view, subset=tag, metric=field)
            current = block[:, j0]
            row = dict(**key, parents=48, seeds=len(cases), mean=current.mean(),
                       p95_parent=np.sort(current)[45])
            for base in ("gray", "full"):
                delta = current - np.mean(values[base, view, tag], 0)[:, j0]
                lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
                row.update({base+"_delta": delta.mean(), base+"_lo": lo, base+"_hi": hi,
                            base+"_wins": int((delta < 0).sum())})
            summaries.append(row)
            if tag == "all":
                for seed, case in zip(SEEDS if name != "gray" else (0,), cases):
                    per_seed.append(dict(**key, seed=seed, mean=case[:, j0].mean()))
    ck.write_rows("prior_audit.csv", summaries)
    ck.write_rows("prior_audit_runs.csv", per_seed)
    ck.write_rows("prior_audit_checks.csv", receipts)
    print("verified", len(summaries), len(per_seed), len(receipts))


if __name__ == "__main__":
    main()
