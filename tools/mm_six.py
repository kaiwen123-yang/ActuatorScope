"""AS-010MS. Post-hoc solver budget check on the already inspected novel group."""

import argparse
import csv
from hashlib import sha256

from flax import serialization
import jax
import jax.numpy as j
import numpy as np

import mm_physics as dyn
import mm_train as tr
from mm_freeze import batches, digest
import score_mismatch as panel
from score_matched import OUT, TOL_RAD, VIEWS, csv_rows, interval, prefix_max, require, rms

NAMES = ("full", "naid", "gru")
METRICS = ("q_all", "regret")
NBOOT = 2000


def extra_steps(h, p, z, center, reg, damping, precision):
    """Hold second-step modulation fixed. Refit on observed history only."""
    def step(current, _):
        r, jac = dyn.linearize(current, h)
        # solve recomputes robust weights as a function of the current residual.
        updated = dyn.solve(current, r, jac, center, precision, reg, damping, j.ones(15))
        return updated, None
    final, _ = jax.lax.scan(step, z, None, length=4)
    return dyn.forecast(final, h, p)[0], final


def cached(name, seed, ledger, ref, mask):
    record = ledger[name, seed]
    with np.load(tr.BASE / "pred" / f"{name}_{seed}.npz", allow_pickle=False) as z:
        q, fitted, choice = z["qhat"], z["z"], z["choice"]
        require(digest(q) == record["qhat_sha_f32"] and digest(fitted) == record["latent_sha_f32"]
                and digest(z["estimate"]) == record["estimate_sha_f32"], "frozen outputs differ")
    require(prefix_max(q, mask) < TOL_RAD, "cached prefix violation")
    require(np.array_equal(rms(q.astype(float)-ref[None, :, :1]).argmin(-1), choice),
            "cached choice mismatch")
    return q, fitted, choice


def forecasts(reference, stop, ix):
    h, plans, ref = tr.data("confirm")
    require(np.array_equal(reference, ref[:, 0]), "reference mismatch")
    plans = np.tile(plans, (2, 1, 1))
    prep = tr.prepare(h)
    mask = np.arange(200) < stop[..., None]
    ledger = {(r["model"], int(r["seed"])): r for r in csv_rows("mm_training.csv")}
    six = jax.jit(jax.vmap(extra_steps))
    checks, frozen = [], {}

    # Identity control: continue the original wide2 solution with the fixed
    # wide6 settings. No learned terms are present in this comparison.
    _, w2, _ = cached("wide2", 0, ledger, ref, mask)
    w6, wz, choice = cached("wide6", 0, ledger, ref, mask)
    baseline, latent = batches(six, h, plans, w2, np.zeros_like(w2), np.full_like(w2, .5),
                               np.full_like(w2, .75), np.ones_like(prep[1]))
    err = np.max(np.abs(baseline.reshape(w6.shape)-w6))
    zerr = np.max(np.abs(latent-wz))
    print("wide2 + 4 vs wide6: max angle (rad), z", err, zerr, flush=True)
    require(err < 1e-5 and zerr < 1e-4, "fixed continuation failed")
    frozen["wide6", 0] = w6[:, ix], choice[:, ix]
    checks.append(dict(model="wide", seed=0, weights_sha="", replay_step=6, max_replay_rad=err,
                       max_replay_z=zerr, changed_replay_choices=np.sum(
                           rms(baseline.reshape(w6.shape).astype(float)-ref[None, :, :1]).argmin(-1) != choice),
                       prefix_rad=prefix_max(w6, mask), q6_sha_f32=digest(w6),
                       choice6_sha_i64=panel.digest(choice, "<i8"), modulation_sha_f32=""))

    for model in NAMES:
        init, run = tr.network(tr.family(model))
        template = init(jax.random.key(0), h[:1])
        network = jax.jit(run)
        for seed in tr.SEEDS:
            old, old_z, pick = cached(model, seed, ledger, ref, mask)
            buf = (tr.WEIGHTS/f"{model}_{seed}.msgpack").read_bytes()
            sha = sha256(buf).hexdigest()
            require(sha == ledger[model, seed]["weights_sha"], "checkpoint SHA mismatch")
            w = serialization.from_bytes(template, buf)
            def compute(history, candidates, *features):
                return network(w, history, features, candidates, j.asarray(tr.code(model)))
            replay, _, _, z, center, reg, damp, precision = batches(compute, h, plans, *prep)
            replay = replay.reshape(old.shape)
            err = np.max(np.abs(replay-old))
            zerr = np.max(np.abs(z-old_z))
            flips = np.sum(rms(replay.astype(float)-ref[None, :, :1]).argmin(-1) != pick)
            print("replay", model, seed, err, zerr, flips, flush=True)
            require(err < 1e-5 and zerr < 1e-4 and not flips, "step two replay mismatch")
            require(np.all(reg > 0) and np.all(damp > 0) and np.all(precision > 0), "invalid weights")
            new, fitted = batches(six, h, plans, z, center, reg, damp, precision)
            require(np.isfinite(new).all() and np.isfinite(fitted).all(), "nonfinite continuation")
            new = new.reshape(old.shape)
            pre = prefix_max(new, mask)
            require(pre < TOL_RAD, f"prefix violation {pre:g} rad")
            choice = rms(new.astype(float)-ref[None, :, :1]).argmin(-1)
            frozen[model+"2", seed] = old[:, ix], pick[:, ix]
            frozen[model+"6", seed] = new[:, ix], choice[:, ix]
            checks.append(dict(model=model, seed=seed, weights_sha=sha, replay_step=2,
                               max_replay_rad=err, max_replay_z=zerr, changed_replay_choices=flips,
                               prefix_rad=pre, q6_sha_f32=digest(new),
                               choice6_sha_i64=panel.digest(choice, "<i8"),
                               modulation_sha_f32=digest(np.column_stack((center, reg, damp, precision)))))
    return frozen, checks


def statistics(per_trace, draws):
    # Shape: seed, parent, source, start, A/B member.
    values = np.stack(per_trace)
    parent = values.mean(axis=(0, 2, 3, 4))
    pair = values.mean(-1)
    n = int(np.ceil(.95*pair[0].size))-1
    sample_p95 = []
    for z in pair:
        resampled = z[draws].reshape(len(draws), -1)
        sample_p95.append(np.partition(resampled, n, axis=-1)[:, n])
    p95 = np.partition(pair.reshape(len(values), -1), n, axis=1)[:, n].mean()
    return {"mean": (parent.mean(), parent[draws].mean(1)),
            "p95": (p95, np.mean(sample_p95, axis=0))}


def score(rows, index, reference, stop):
    ix = index[:, [2, 3]]
    require(ix.shape == (48, 2, 2, 2) and panel.SOURCES[2:] == ("unseen", "combo"), "novel scope")
    frozen, checks = forecasts(reference, stop, ix)
    # All nine new forecasts are fixed in memory before reopening reviewed labels.
    q = panel.read_labels(rows, stop)[0][ix]
    costs = 1000*rms(q-reference[ix][..., None, :])
    gaps = costs-costs.min(-1, keepdims=True)
    draws = np.random.default_rng(92026).integers(48, size=(NBOOT, 48))
    old = {(r["model"], r["view"]): r for r in csv_rows("mm_score.csv") if r["group"] == "novel"}
    groups = ["wide6"]+[m+str(t) for m in NAMES for t in (2, 6)]
    summary, runs, diffs = [], [], []
    for v, view in enumerate(VIEWS):
        cache = {}
        for model in groups:
            seeds = (0,) if model == "wide6" else tr.SEEDS
            metrics = {k: [] for k in METRICS}
            for seed in seeds:
                pred, pick = frozen[model, seed]
                loss = np.take_along_axis(gaps, pick[v, ..., None], -1)[..., 0]
                metrics["q_all"].append(1000*rms(pred[v].astype(float)-q).mean(-1))
                metrics["regret"].append(loss)
                values = {}
                for k, a in metrics.items():
                    x = a[-1]
                    values[k] = x.mean()
                    values[k+"_p95"] = np.sort(x.mean(-1).ravel())[182]
                    values[k+"_worst"] = x.max()
                runs.append(dict(view=view, model=model, seed=seed, **values))
            row = dict(view=view, model=model, seeds=len(seeds), parents=48, traces=384)
            for k, a in metrics.items():
                for metric, (val, samples) in statistics(a, draws).items():
                    field = k if metric == "mean" else k+"_p95"
                    cache[model, field] = val, samples
                    row[field] = val
                    row[field+"_lo"], row[field+"_hi"] = interval(samples)
                    prior = "wide6" if model == "wide6" else model[:-1] if model.endswith("2") else None
                    if prior:
                        require(abs(float(old[prior, view][field])-val) < 1e-8, "old metric mismatch")
                row[k+"_worst"] = np.max(a)
            summary.append(row)
            print(view, model, *(round(row[k], 6) for k in ("q_all", "q_all_p95", "regret", "regret_p95")))
        for group in NAMES:
            model = group+"6"
            for ref in (group+"2", "wide6"):
                for k in ("q_all", "q_all_p95", "regret", "regret_p95"):
                    b, bs = cache[model, k]
                    a, a_s = cache[ref, k]
                    lo, hi = interval(bs-a_s)
                    diffs.append(dict(view=view, model=model, reference=ref, metric=k, parents=48,
                                      result=b, baseline=a, delta=b-a, lo=lo, hi=hi))
    return {"": summary, "_runs": runs, "_comparisons": diffs, "_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save small score and audit tables")
    args = parser.parse_args()
    require(jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest",
            "use JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest")
    rows, _, index, reference, stop = panel.inputs()
    results = score(rows, index, reference, stop)
    if args.write:
        for suffix, data in results.items():
            with (OUT/f"mm_six{suffix}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)


if __name__ == "__main__":
    main()
