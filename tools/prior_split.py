"""AS-010MX. Factor the inertia initialization and prior center on old factorial data."""
import hashlib
import os
import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat

import causal_kernel as ck
import joint_dynamics as dyn
from joint_id import OUT, SEEDS, data
from mm_prior_audit import FIELDS, estimate as original_estimate


def separate(start, center, h, plans):
    """Mirror the two-step robust update in joint_dynamics.refine, splitting z0's roles."""
    def step(z, _):
        r = dyn.residual(z, h)
        jac = jax.jacfwd(dyn.residual)(z, h)
        weight = jax.lax.rsqrt(1.+j.square(r/3.))
        jt = jac.T * weight
        matrix = jt @ jac + 1.25*j.eye(dyn.D)
        grad = jt @ r + .5*(z-center)
        delta = j.linalg.solve(matrix, grad)
        return dyn.clamp(z-1.8*j.tanh(delta/1.8)), None
    z = jax.lax.scan(step, start, None, length=2)[0]
    pred, state = dyn.estimate(z, h, plans)
    residual = dyn.residual(z, h)
    return z, pred, state, j.mean(j.sqrt(1.+residual**2)-1.)


def evaluate(run, *arrays):
    blocks = [run(*(a[i:i+128] for a in arrays)) for i in range(0, len(arrays[0]), 128)]
    vals = tuple(np.concatenate([np.asarray(t) for t in part]) for part in zip(*blocks))
    assert all(np.isfinite(a).all() for a in vals)
    return vals


def collect():
    h, p, ref = data(False)
    plans = np.tile(p, (2, 1, 1))
    metadata = ck.read_rows("factorial_manifest.csv")
    y = loadmat(ck.LOCAL/"factorial/labels.mat", variable_names=["q"])["q"].transpose(1, 2, 0)
    assert all(ck.digest(a.T) == r["q_sha256"] for a, r in zip(y, metadata))
    parent = np.array([r["parent_id"] for r in metadata]).reshape(48, 48)
    assert len(np.unique(parent)) == 48 and (parent == parent[:, :1]).all()
    truth = np.asarray([[float(r[k]) for k in ("ratio", "friction_scale", "hz")] for r in metadata])
    cuts = {"all": np.ones(len(y), dtype=bool), "low_load": truth[:, 0] == .75,
            "high_load": truth[:, 0] == 1.2}
    costs = 1000*ck.rms(y.astype(float)-ref[:, :1])
    expected = {(r["model"], int(r["seed"])): r for r in ck.read_rows("prior_audit_checks.csv")}
    split = jax.jit(jax.vmap(separate))
    original = jax.jit(jax.vmap(original_estimate))
    values, checks = {}, []
    for seed in SEEDS:
        with np.load(OUT/f"refine_{seed}.npz") as cache:
            prior = cache["prior"]
        assert prior.shape == (4608, 11)
        assert hashlib.sha256(prior.tobytes()).hexdigest() == expected["full", seed]["prior_input_sha256"]
        neutral = prior.copy()
        neutral[:, 8] = 0
        for name, first, penalty in [("00", prior, prior), ("10", neutral, prior),
                                    ("01", prior, neutral), ("11", neutral, neutral)]:
            z, pred, state, hist = evaluate(split, first, penalty, h, plans)
            receipt = hashlib.sha256(first.tobytes()+penalty.tobytes()+z.tobytes()+pred.tobytes()).hexdigest()
            row = dict(cell="C"+name, seed=seed, digest=receipt, previous="", z_peak="", q_peak_rad="")
            if name in ("00", "11"):
                old = "full" if name == "00" else "ratio_reset"
                z1, pred1, _, _ = evaluate(original, first, h, plans)
                prior_hash = hashlib.sha256(first.tobytes()+z1.tobytes()+pred1.tobytes()).hexdigest()
                assert prior_hash == expected[old, seed]["prior_z_q_sha256"], (old, seed, prior_hash)
                dz = float(np.max(abs(z-z1)))
                dq = float(np.max(abs(pred-pred1)))
                print(seed, name, "endpoint drift", dz, dq, flush=True)
                assert dz == 0 and dq == 0
                row.update(previous=old, z_peak=dz, q_peak_rad=dq)
            checks.append(row)
            for i, view in enumerate(("nominal", "stress")):
                q = pred.reshape(2, 2304, 9, 200)[i].astype(float)
                error = 1000*ck.rms(q-y).mean(1)
                choice = ck.rms(q-ref[:, :1]).argmin(-1)
                regret = costs[np.arange(len(y)), choice]-costs.min(1)
                theta = state.reshape(2, 2304, 8)[i, :, 5:]
                metrics = np.column_stack([error, regret, abs(theta-truth), hist.reshape(2, -1)[i]])
                for tag, mask in cuts.items():
                    arr = metrics[mask].reshape(48, -1, metrics.shape[1]).mean(1)
                    values.setdefault((view, tag, name), []).append(arr)
            print("computed", name, seed, flush=True)
    ck.write_rows("prior_split_checks.csv", checks)
    return values


def summarize(values):
    draws = np.random.default_rng(120610).integers(48, size=(3000, 48))
    summary, contrasts, runs = [], [], []
    prev = {(r["model"], r["view"], r["subset"], r["metric"]): float(r["mean"])
            for r in ck.read_rows("prior_audit.csv")}
    for view in ("nominal", "stress"):
        for tag in ("all", "low_load", "high_load"):
            cells = {c: np.mean(values[view, tag, c], 0) for c in ("00", "10", "01", "11")}
            a, b, c, d = cells.values()
            effect = {"start": ((b-a)+(d-c))/2, "center": ((c-a)+(d-b))/2,
                      "interaction": (d-c)-(b-a), "both": d-a, "start_at_learned": b-a,
                      "start_at_zero": d-c, "center_at_learned": c-a, "center_at_zero": d-b}
            for k, metric in enumerate(FIELDS[:6]):
                key = dict(view=view, subset=tag, metric=metric)
                for name, block in cells.items():
                    vals = block[:, k]
                    if name in ("00", "11"):
                        old = "full" if name == "00" else "ratio_reset"
                        assert np.isclose(vals.mean(), prev[old, view, tag, metric], rtol=0, atol=1e-12)
                    summary.append(dict(**key, cell="C"+name, mean=vals.mean(), p95_parent=np.sort(vals)[45]))
                    if tag == "all":
                        for seed, series in zip(SEEDS, values[view, tag, name]):
                            runs.append(dict(**key, cell="C"+name, seed=seed, mean=series[:, k].mean()))
                for name, effect_block in effect.items():
                    vals = effect_block[:, k]
                    lo, hi = np.quantile(vals[draws].mean(1), [.025, .975])
                    contrasts.append(dict(**key, contrast=name, mean=vals.mean(), lo=lo, hi=hi,
                                          negative_parents=int((vals < 0).sum())))
    ck.write_rows("prior_split.csv", summary)
    ck.write_rows("prior_split_effects.csv", contrasts)
    ck.write_rows("prior_split_runs.csv", runs)
    print("PASS", len(summary), len(contrasts), len(runs))


if __name__ == "__main__":
    assert len(os.sched_getaffinity(0)) <= 6
    assert jax.default_backend() == "cpu" and jax.config.jax_default_matmul_precision == "highest"
    summarize(collect())
