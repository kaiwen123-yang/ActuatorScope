"""AS-010JV. Full factorial forecast audit. Only --score opens labels.mat."""
import argparse
import csv
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.io import loadmat

from score_matched import (BOOT_SEED, BRANCHES, NBOOT, OUT, REPS, ROOT, TOL_RAD,
                           VIEWS, csv_rows, digest, interval, metrics,
                           percentile, prefix_max, require, rms)

DATA = ROOT / "local/factorial"
CACHE = ROOT / "local/joint"
MODELS = dict(na=REPS, kernel=(0,), gray=(0,), gru=REPS, prior=REPS,
              joint=REPS, refine=REPS, naid=REPS)
COMPARE = [("refine", m) for m in MODELS if m != "refine"] + [
    ("joint", "prior"), ("naid", "na")]
FACTORS = dict(ratio=(.75, 1.2), friction_scale=(1., 1.25), hz=(210, 110, 320), moving=(0, 1))
CELLS = list(product(*FACTORS.values()))
METRICS = ("q_all", "regret", "q0", "effect")
FIXED = "small-"
PARENTS, N, CHUNK = 48, 2304, 96


def layout(rows):
    """Use explicit identities, never assume blocks of adjacent traces are paired."""
    parents = sorted({r["parent_id"] for r in rows})
    require(len(parents) == PARENTS and len(rows) == N, "expected 48 x 24 x 2 traces")
    index = np.full((PARENTS, len(CELLS), 2), -1, dtype=int)
    for i, r in enumerate(rows):
        cell = tuple(float(r[k]) for k in FACTORS)
        require(int(r["condition"]) == CELLS.index(cell)+1, "factor assignment mismatch")
        key = parents.index(r["parent_id"]), CELLS.index(cell), ("A", "B").index(r["member"])
        require(int(r["local_column"]) == i+1 and index[key] == -1, "column or cell collision")
        index[key] = i
    require((index >= 0).all(), "factorial cell missing")
    pair = np.array([r["pair_id"] for r in rows])[index]
    require(np.array_equal(pair[..., 0], pair[..., 1]) and np.unique(pair).size == N//2,
            "incorrect A/B membership")
    require(len({r["trace_id"] for r in rows}) == N, "duplicate trace")
    return parents, index


def inputs():
    rows = sorted(csv_rows("factorial_manifest.csv"), key=lambda r: int(r["local_column"]))
    parents, index = layout(rows)
    v3 = csv_rows("continuous_manifest.csv")
    old = v3 + csv_rows("new_conditions_manifest.csv") + csv_rows("transfer_manifest.csv")
    require(set(parents).isdisjoint(r["parent_id"] for r in old), "reused parent")
    seeds = {r[k] for k in ("seed", "obs_seed") for r in rows}
    require(len(seeds) == 96 and seeds.isdisjoint(r[k] for k in ("seed", "obs_seed") for r in old),
            "reused seed")
    require({r["command_sha256"] for r in rows}.isdisjoint(r["command_sha256"] for r in old),
            "reused history")
    data = loadmat(DATA / "inputs.mat", variable_names=["past", "stress", "plan"])
    for key in ("past", "stress"):
        a = data.pop(key)
        require(a.shape == (200, 8, N) and np.isfinite(a).all(), f"invalid {key}")
        for i, r in enumerate(rows):
            require(digest(a[:, :, i].T, "<f4") == r[key+"_sha256"], f"{key} SHA at {i+1}")
    plan = data["plan"].transpose(1, 2, 0)
    require(plan.shape == (N, 9, 200) and np.isfinite(plan).all(), "invalid plans")
    for i, r in enumerate(rows):
        require(digest(plan[i], "<f4") == r["plan_sha256"], f"plan SHA at {i+1}")
    probes = csv_rows("factorial_branches.csv")
    lookup = {(r["parent_id"], int(r["index"])): r for r in probes}
    require(len(lookup) == len(probes) == 9*PARENTS, "branch count")
    earlier = v3 + csv_rows("new_conditions_branches.csv") + csv_rows("new_held_source.csv")
    prior = {r["plan_sha256"] for r in earlier}
    prior.update(r[k] for r in csv_rows("transfer_branches.csv")
                 for k in ("plan_sha256", "raw_plan_sha256"))
    new = {r[k] for r in probes for k in ("plan_sha256", "raw_plan_sha256")}
    require(len(new) == 18*PARENTS and not (prior & new), "reused command")
    # Every factor level uses the same command family for the given parent.
    # Keep lengths, not the 2304 x 8 x 200 masks, outside the scoring batches.
    stop = np.empty((N, 8), int)
    for p, parent in enumerate(parents):
        ix = index[p].ravel()
        require(len({rows[i]["plan_sha256"] for i in ix}) == 1, "unpaired plans")
        raw = plan[ix[0]]
        held = raw[:, (np.arange(200)//17)*17]
        for k, name in enumerate(BRANCHES):
            r = lookup[parent, k+1]
            require(r["branch"] == name and digest(raw[k], "<f4") == r["raw_plan_sha256"] and
                    digest(held[k], "<f4") == r["plan_sha256"], "branch metadata")
            if k:
                change = np.flatnonzero(held[k] != held[0])
                require(len(change) and change[0] < 199, "empty effective interval")
                b = int(change[0])
                require(b == int(r["shared_ms"]) and b+1 == int(r["unchanged_ms"]), "clock mismatch")
                stop[ix, k-1] = b+1
    return rows, parents, index, plan[:, 0].astype(float), stop


def read_q(rows):
    # No hidden state is needed to score trajectory predictions or choices.
    q = loadmat(DATA / "labels.mat", variable_names=["q"])["q"].transpose(1, 2, 0)
    require(q.shape == (N, 9, 200) and np.isfinite(q).all(), "invalid responses")
    for i, r in enumerate(rows):
        require(digest(q[i], "<f4") == r["q_sha256"], f"response SHA at {i+1}")
    return q


def scan(model, seed, reference, stop, q=None):
    """One forecast file at a time. Convert only CHUNK rows at once to float64."""
    stem = f"{model}_{seed}"
    with np.load(CACHE / f"{stem}.npz", allow_pickle=False) as data:
        pred, choice = data["qhat"], data["choice"]
    require(pred.shape == (2, N, 9, 200) and choice.shape == (2, N), f"{stem} shapes")
    require(np.issubdtype(choice.dtype, np.integer), f"{stem} choices must be integers")
    fingerprint, peak = sha256(), 0.
    values, branches = {}, []
    for side, view in enumerate(VIEWS):
        scores = {}
        totals = np.zeros((4, 9))
        for start in range(0, N, CHUNK):
            sl = slice(start, start+CHUNK)
            f, picked = pred[side, sl].astype(float), choice[side, sl]
            require(np.isfinite(f).all(), f"{stem} nonfinite forecasts")
            fingerprint.update(np.ascontiguousarray(f, dtype="<f8"))
            ref = reference[sl, None, :]
            require(np.array_equal(rms(f-ref).argmin(1), picked), f"{stem} inconsistent choices")
            mask = np.arange(200) < stop[sl, :, None]
            peak = max(peak, prefix_max(f, mask))
            require(peak < TOL_RAD, f"{stem} prefix violation {peak:g} rad")
            if q is None:
                continue
            y = q[sl].astype(float)
            require(prefix_max(y, mask) == 0., "source response precedes command")
            costs = 1000*rms(y-ref)
            z, err, eff = metrics(f, picked, y, costs, mask, BRANCHES.index(FIXED))
            for t in (20, 50):
                z[f"q_all_{t}"] = 1000*rms(f[..., :t]-y[..., :t]).mean(1)
            for key, arr in z.items():
                if key not in scores:
                    scores[key] = np.empty(N, arr.dtype)
                scores[key][sl] = arr
            totals[0] += np.bincount(picked.astype(int), minlength=9)
            totals[1] += costs.sum(0)
            totals[2] += err.sum(0)
            totals[3, 1:] += eff.sum(0)
        if q is not None:
            values[view] = scores
            for k, name in enumerate(BRANCHES):
                branches.append(dict(model=model, seed=seed, view=view, branch=name,
                                     selected=int(totals[0, k]), cost=totals[1, k]/N,
                                     q_rmse=totals[2, k]/N, effect=totals[3, k]/N if k else None,
                                     min_ticks=200-stop[:, k-1].max() if k else None,
                                     max_ticks=200-stop[:, k-1].min() if k else None))
    check = dict(model=model, seed=seed, choices=choice.size, prefix_checks=8*choice.size,
                 max_prefix_rad=peak, qhat_sha256=fingerprint.hexdigest(),
                 choice_sha256=digest(choice, "<i8"))
    return check, values, branches


def preflight(reference, stop):
    configs = [(m, s) for m in MODELS for s in MODELS[m]]
    expected = {f"{m}_{s}.npz" for m, s in configs}
    files = {p.name for p in CACHE.glob("*.npz")}
    require(expected <= files, f"missing forecasts: {sorted(expected-files)}")
    checks = {}
    for m, s in configs:
        checks[m, s] = scan(m, s, reference, stop)[0]
    receipt = "".join(f"{m},{s},{r['qhat_sha256']},{r['choice_sha256']}\n"
                      for (m, s), r in sorted(checks.items()))
    print(f"{len(checks)} forecasts, {sum(r['choices'] for r in checks.values())} choices verified")
    print("joint frozen prediction SHA-256", sha256(receipt.encode()).hexdigest(), flush=True)
    return checks


def bootstrap():
    # Row j counts the 48 parents drawn with replacement for replicate j.
    draws = np.random.default_rng(BOOT_SEED).integers(PARENTS, size=(NBOOT, PARENTS))
    weight = np.zeros((NBOOT, PARENTS))
    np.add.at(weight, (np.arange(NBOOT)[:, None], draws), 1.)
    return weight/PARENTS


def ci(weights, paired):
    require(paired.shape == (PARENTS, len(METRICS)), "incorrect bootstrap unit")
    return interval(np.einsum("bp,pm->bm", weights, paired))


def cells():
    for i, cell in enumerate(CELLS):
        yield i, dict(condition=i+1, **dict(zip(FACTORS, cell)))


def marginal(pair):
    """Contrast each level against its reference, matched on all remaining factors."""
    grid = np.asarray(CELLS)
    for axis, (key, levels) in enumerate(FACTORS.items()):
        other = np.arange(len(FACTORS)) != axis
        for level in levels[1:]:
            low = grid[:, axis] == levels[0]
            high = grid[:, axis] == level
            require(np.array_equal(grid[low][:, other], grid[high][:, other]), "unmatched contrast")
            baseline, changed = pair[:, low], pair[:, high]
            spec = dict(factor=key, initial=levels[0], changed=level, cells_per_level=int(low.sum()))
            yield spec, baseline.mean(1), changed.mean(1)


def describe(rows, index, scores):
    """Combine seed scores, retaining the worst individual trace across all seeds."""
    trace = np.array([r["trace_id"] for r in rows])
    out = dict(seeds=len(scores), parents=PARENTS, pairs=index.size//2, traces=index.size, fixed=FIXED)
    for key in next(iter(scores.values())):
        z = np.stack([r[key][index] for r in scores.values()])
        out[key] = z.mean()
        if key in METRICS:
            means = z.reshape(len(scores), -1).mean(-1)
            out[key+"_seed_sd"] = means.std(ddof=1) if len(means)>1 else None
            out[key+"_p95"] = np.mean([percentile(x.reshape(-1, 2).mean(1)) for x in z])
        if key in (*METRICS, "delta_original"):
            run, pos = divmod(int(z.argmax()), index.size)
            out["worst_"+key] = z.max()
            out["trace_"+key] = trace[index.ravel()[pos]]
            out["worst_"+key+"_seed"] = list(scores)[run]
    return out


def contrast(weights, before, after, **info):
    d = after-before
    lo, hi = ci(weights, d)
    for j, key in enumerate(METRICS):
        a = before[:, j].mean()
        delta = d[:, j]
        yield dict(**info, metric=key, parents=PARENTS, baseline=a, result=after[:, j].mean(),
                   delta=delta.mean(), lo=lo[j], hi=hi[j], parents_better=np.sum(delta < -1e-9),
                   parents_tied=np.sum(np.abs(delta) <= 1e-9), parents_worse=np.sum(delta > 1e-9))


def report_model(out, view, model, rows, names, index, scores, weights):
    info = dict(model=model, view=view)
    for seed, vals in scores.items():
        out["_runs"].append(dict(**info, seed=seed, **describe(rows, index, {seed: vals}),
                                 worse_original_count=np.sum(vals["worse_original"]),
                                 worse_fixed_count=np.sum(vals["worse_fixed"])))
    # One row per A/B pair, preserving the 24 correlated cells of one parent.
    per_trace = np.mean([np.column_stack([r[k] for k in METRICS]) for r in scores.values()], axis=0)
    pair = per_trace[index].mean(2)
    parent = pair.mean(1)
    for i, name in enumerate(names):
        out["_parents"].append(dict(**info, parent_id=name, **dict(zip(METRICS, parent[i]))))
        for c in range(len(CELLS)):
            out["_pairs"].append(dict(**info, parent_id=name, condition=c+1,
                                      **dict(zip(METRICS, pair[i, c]))))
    for spec, a, b in marginal(pair):
        out["_factors"].extend(contrast(weights, a, b, **info, **spec))
    for c, spec in [(-1, {})] + list(cells()):
        ix = index if c < 0 else index[:, c]
        points = parent if c < 0 else pair[:, c]
        z = describe(rows, ix, scores)
        lo, hi = ci(weights, points)
        for j, key in enumerate(METRICS):
            require(np.isclose(z[key], points[:, j].mean(), atol=1e-10, rtol=0), "mean mismatch")
            z[key+"_lo"], z[key+"_hi"] = lo[j], hi[j]
        out["" if c < 0 else "_cells"].append(dict(**info, **spec, **z))
    print(model, view, *(f"{x:.6g}" for x in parent.mean(0)), flush=True)
    return pair


def compare(out, view, pairs, weights):
    desc = {(r["model"], r.get("condition", 0)): r for table in ("", "_cells")
            for r in out[table] if r["view"] == view}
    for model, ref in COMPARE:
        info = dict(view=view, model=model, reference=ref)
        a, b = pairs[ref], pairs[model]
        for c, spec in [(-1, {})] + list(cells()):
            before, after = (a.mean(1), b.mean(1)) if c < 0 else (a[:, c], b[:, c])
            x, y = desc[ref, c+1], desc[model, c+1]
            for r in contrast(weights, before, after, **info, **spec):
                k = r["metric"]
                r["gain_pct"] = -100*r["delta"]/r["baseline"] if r["baseline"]>1e-9 else None
                r["p95_delta"] = y[k+"_p95"] - x[k+"_p95"]
                r["worst_delta"] = y["worst_"+k] - x["worst_"+k]
                out["_comparisons" if c<0 else "_cell_comparisons"].append(r)
        # Difference in the factor-induced error change of model and reference.
        for (spec, a0, a1), (_, b0, b1) in zip(marginal(a), marginal(b)):
            out["_interactions"].extend(contrast(weights, a1-a0, b1-b0, **info, **spec))


def score(rows, names, index, reference, stop, checks):
    require({r["fixed"] for r in csv_rows("matched_score_cal.csv")} == {FIXED},
            "fixed branch differs from the earlier calibration")
    q = read_q(rows)
    weights = bootstrap()
    out = {k: [] for k in ("", "_runs", "_pairs", "_parents", "_cells", "_factors",
                           "_comparisons", "_cell_comparisons", "_interactions", "_branches")}
    out["_checks"] = list(checks.values())
    paired = {v: {} for v in VIEWS}
    print("model view", *METRICS, "(mrad)")
    for model, seeds in MODELS.items():
        scores = {v: {} for v in VIEWS}
        for seed in seeds:
            check, values, branches = scan(model, seed, reference, stop, q)
            require(check == checks[model, seed], f"{model}_{seed} changed after preflight")
            out["_branches"].extend(branches)
            for view in VIEWS:
                scores[view][seed] = values[view]
        for view in VIEWS:
            paired[view][model] = report_model(out, view, model, rows, names, index, scores[view], weights)
    for view in VIEWS:
        compare(out, view, paired[view], weights)
    for suffix, records in out.items():
        path = OUT / f"joint_score{suffix}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            for row in records:
                # Preserve unrounded numbers in all computations and write compact tables.
                writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
        print(path.name, len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="verify predictions without labels (default)")
    mode.add_argument("--score", action="store_true", help="read simulation q and write evaluation tables")
    args = parser.parse_args()
    rows, names, index, reference, stop = inputs()
    checks = preflight(reference, stop)
    if args.score:
        score(rows, names, index, reference, stop, checks)


if __name__ == "__main__":
    main()
