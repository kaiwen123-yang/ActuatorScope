"""AS-010OV. Check input and prediction digests before opening simulation responses.
--score requires exactly the digest printed by --check-inputs, for the same panel.
"""
import argparse
import csv
from hashlib import sha256

import numpy as np
from scipy.io import loadmat

from score_joint import FIXED, PARENTS, bootstrap
from score_matched import (BRANCHES, OUT, REPS, ROOT, TOL_RAD, VIEWS, csv_rows, digest,
                           interval, metrics, percentile, prefix_max, require, rms)

N = 1536
SOURCES = ("base", "gear", "filter", "both", "unseen", "unseen_gear", "unseen_filter", "unseen_both")
GROUPS = {"novel": (4, 5, 6, 7), "seen": (0, 1, 2, 3), "all": tuple(range(8)),
          **{name: (i,) for i, name in enumerate(SOURCES)}}
FIELDS = ("regret", "q_all", "q0", "effect", "friction_mae")
NO_ESTIMATE = {"na", "na_dec", "kernel"}
CHUNK = 96
MODEL_SEEDS = dict(wide2=(0,), wide6=(0,), kernel=(0,), na=REPS, na_dec=REPS, old=REPS,
                   orth=REPS, decision=REPS, both=REPS, gru=REPS, naid=REPS, muonly=REPS)
COMPARE = [("both", m) for m in MODEL_SEEDS if m != "both"] + [
    ("orth", "old"), ("decision", "old"), ("na_dec", "na"), ("muonly", "decision")]
ZERO = {m: MODEL_SEEDS[m] for m in ("wide2", "wide6", "both", "gru", "naid", "old")}
ACTIVE = dict(ZERO, fixed=REPS, random=REPS)
DATA = ROOT / "local/orth"
FACTORS = dict(gear=(-1, 1, 0, 0), gear_with_filter=(0, 0, -1, 1),
               filter=(-1, 0, 1, 0), filter_with_gear=(0, -1, 0, 1),
               gear_marginal=(-.5, .5, -.5, .5), filter_marginal=(-.5, -.5, .5, .5),
               interaction=(1, -1, -1, 1))


def layout(rows):
    parents = sorted({r["parent_id"] for r in rows})
    require(len(rows) == N and len(parents) == PARENTS, "incorrect number of histories or parents")
    idx = np.full((PARENTS, 8, 2, 2), -1, dtype=int)
    for i, r in enumerate(rows):
        slot = (parents.index(r["parent_id"]), SOURCES.index(r["source"]), int(r["moving"]),
                ("A", "B").index(r["member"]))
        require(int(r["local_column"]) == i+1 and slot[2] in (0, 1) and idx[slot] == -1,
                f"bad local column or repeated history {i+1}")
        idx[slot] = i
    require((idx >= 0).all(), "missing history")
    pair = np.array([r["pair_id"] for r in rows])[idx]
    require(len(np.unique(pair)) == N//2 and np.array_equal(pair[..., 0], pair[..., 1]), "invalid pair")
    require(len({r["trace_id"] for r in rows}) == N, "duplicate trace")
    for ix in idx:
        for key in ("seed", "obs_seed", "plan_sha256", "ratio", "friction_scale", "hz"):
            require(len({rows[i][key] for i in ix.ravel()}) == 1, f"unmatched {key}")
    return parents, idx


def inputs():
    rows = sorted(csv_rows("orth_manifest.csv"), key=lambda r: int(r["local_column"]))
    names, index = layout(rows)
    previous = csv_rows("mismatch_manifest.csv")
    require(set(names).isdisjoint(r["parent_id"] for r in previous), "previous parent reused")
    raw = loadmat(DATA / "confirm_inputs.mat", variable_names=["past", "stress", "plan"])
    for field in ("past", "stress"):
        x = raw.pop(field)
        require(x.shape == (200, 8, N) and np.isfinite(x).all(), field)
        for i, r in enumerate(rows):
            require(digest(x[:, :, i].T, "<f4") == r[field+"_sha256"], f"{field} SHA at {i+1}")
    plan = raw["plan"].transpose(1, 2, 0)
    require(plan.shape == (N, 9, 200) and np.isfinite(plan).all(), "incorrect plans")
    for i, r in enumerate(rows):
        require(digest(plan[i], "<f4") == r["plan_sha256"], f"plan SHA at {i+1}")
    probes = csv_rows("orth_branches.csv")
    lookup = {(r["parent_id"], int(r["index"])): r for r in probes}
    require(len(lookup) == len(probes) == 9*PARENTS, "incomplete branch manifest")
    stop = np.empty((N, 8), dtype=int)
    for p, name in enumerate(names):
        ix = index[p].ravel()
        original = plan[ix[0]]
        held = original[:, (np.arange(200)//17)*17]
        for k, label in enumerate(BRANCHES):
            meta = lookup[name, k+1]
            require(meta["branch"] == label and digest(original[k], "<f4") == meta["raw_plan_sha256"]
                    and digest(held[k], "<f4") == meta["plan_sha256"], f"plan identity {name} {label}")
            if k:
                changed = np.flatnonzero(held[k] != held[0])
                require(len(changed) and changed[0] < 199, "empty scoring window")
                b = int(changed[0])
                require(b == int(meta["shared_ms"]) and b+1 == int(meta["unchanged_ms"]), "clock")
                stop[ix, k-1] = b+1
    return rows, names, index, plan[:, 0].astype(float), stop


def labels(rows, stop):
    data = loadmat(DATA / "confirm_labels.mat", variable_names=["q", "state"])
    q, state = data["q"].transpose(1, 2, 0), data["state"]
    require(q.shape == (N, 9, 200) and state.shape == (N, 5), "response shape")
    require(np.isfinite(q).all() and np.isfinite(state).all(), "invalid response")
    require(prefix_max(q, np.arange(200) < stop[..., None]) == 0, "noncausal simulation")
    for i, row in enumerate(rows):
        require(digest(q[i], "<f4") == row["q_sha256"] and digest(state[i], "<f4") == row["state_sha256"],
                f"label SHA at {i+1}")
    scale = np.array([float(r["friction_scale"]) for r in rows])
    require(np.isfinite(scale).all(), "invalid friction setting")
    return q, scale


def scan(cache, model, seed, reference, stop, truth=None):
    stem = f"{model}_{seed}"
    with np.load(cache / f"{stem}.npz", allow_pickle=False) as f:
        forecast, choice = f["qhat"], f["choice"]
        est = None if model in NO_ESTIMATE else f["estimate"].astype(float)
        probe = f["probe"] if cache.name == "active" else None
    require(forecast.shape == (2, N, 9, 200) and choice.shape == (2, N), f"{stem} shape")
    require(np.issubdtype(choice.dtype, np.integer), f"{stem} choice dtype")
    if est is not None:
        require(est.shape == (2, N, 8) and np.isfinite(est).all(), f"{stem} estimates")
    fingerprint = sha256()
    peak, values = 0., {}
    for v, view in enumerate(VIEWS):
        arrays = {}
        for i in range(0, N, CHUNK):
            sl = slice(i, i+CHUNK)
            pred = np.ascontiguousarray(forecast[v, sl], dtype="<f8")
            fingerprint.update(pred)
            require(np.isfinite(pred).all(), f"{stem} nonfinite predictions")
            ref = reference[sl, None, :]
            selected = choice[v, sl]
            require(np.array_equal(rms(pred-ref).argmin(-1), selected), f"{stem} choice mismatch")
            mask = np.arange(200) < stop[sl, :, None]
            peak = max(peak, prefix_max(pred, mask))
            require(peak < TOL_RAD, f"{stem} prefix drift {peak:g} rad")
            if truth is None:
                continue
            q = truth[0][sl].astype(float)
            costs = 1000*rms(q-ref)
            z = metrics(pred, selected, q, costs, mask, BRANCHES.index(FIXED))[0]
            if est is not None:
                z["friction_mae"] = np.abs(est[v, sl, 6]-truth[1][sl])
            for name in (*FIELDS, "worse_original", "worse_fixed", "original_regret", "fixed_regret",
                         "delta_original", "keep_original"):
                if name in z:
                    arrays.setdefault(name, []).append(z[name])
        values[view] = {k: np.concatenate(parts) for k, parts in arrays.items()}
    check = dict(model=model, seed=seed, choices=choice.size, prefix_checks=choice.size*8,
                 max_prefix_rad=peak, qhat_sha256=fingerprint.hexdigest(), choice_sha256=digest(choice, "<i8"),
                 estimate_sha256="" if est is None else digest(est),
                 probe_sha256="" if probe is None else digest(probe, "<i8"))
    return check, values, probe


def preflight(active, reference, stop, idx):
    checks = {}
    shared, counts = None, []
    panels = {"pred": ZERO, "active": ACTIVE} if active else {"pred": MODEL_SEEDS}
    for role, models in panels.items():
        for m, seeds in models.items():
            for s in seeds:
                check, _, probe = scan(DATA/role, m, s, reference, stop)
                if role == "active":
                    require(probe.shape == (2, N) and np.issubdtype(probe.dtype, np.integer)
                            and np.all((probe >= 0) & (probe < 4)), "invalid probe vector")
                    aligned = probe[:, idx]
                    require(np.all(aligned == aligned[..., :1, :1]), "inconsistent parent-source probe")
                    if m in ZERO:
                        if shared is None:
                            shared = probe
                        require(np.array_equal(probe, shared), "adaptive probe differs across methods")
                    if m == "fixed":
                        require(np.unique(probe).size == 1, "fixed probe is not constant")
                    for v, view in enumerate(VIEWS):
                        ids = aligned[v, :, :, 0, 0]
                        for group, sources in GROUPS.items():
                            used = ids[:, list(sources)].ravel()
                            counts.append(dict(model=m, seed=s, view=view, group=group,
                                               parent_sources=len(used),
                                               **{f"probe{k}": np.sum(used == k) for k in range(4)}))
                checks[role, m, s] = dict(panel=role, **check)
    require(checks, "no registered models")
    receipt = "".join(f"{panel},{m},{s},{r['qhat_sha256']},{r['choice_sha256']},"
                      f"{r['estimate_sha256']},{r['probe_sha256']}\n"
                      for (panel, m, s), r in sorted(checks.items()))
    signature = sha256(receipt.encode()).hexdigest()
    print(f"{len(checks)} forecasts, {sum(r['choices'] for r in checks.values())} choices")
    print("AS-010OV SHA-256", signature, flush=True)
    return checks, signature, counts


def unit(metric, group):
    if metric != "friction_mae":
        return "mrad"
    if group in ("seen", *SOURCES[:4]):
        return "scale"
    return "mixed" if group == "all" else "effective"


def bounds(weights, parent):
    return interval(np.einsum("bp,p...->b...", weights, parent))


def run_stats(metrics_by_trace, ix):
    row = {}
    for key in FIELDS:
        v = metrics_by_trace[key][ix] if key in metrics_by_trace else None
        row[key] = np.mean(v) if v is not None else None
        row[key+"_p95"] = percentile(v.reshape(-1, 2).mean(1)) if v is not None else None
        row[key+"_worst"] = np.max(v) if v is not None else None
    for key in ("worse_original", "worse_fixed", "original_regret", "fixed_regret", "keep_original"):
        row[key] = metrics_by_trace[key][ix].mean()
    row["worst_delta_original"] = metrics_by_trace["delta_original"][ix].max()
    return row


def aggregate(out, view, model, names, index, data, weights):
    """Score each seed separately. One parent comprises all eight source interventions."""
    scores = {s: d[view] for s, d in data.items()}
    info = dict(model=model, view=view)
    fields = FIELDS[:-1] if model in NO_ESTIMATE else FIELDS
    means = np.mean([np.column_stack([z[key] for key in fields]) for z in scores.values()], axis=0)
    source = means[index].mean(axis=(2, 3))
    if out is not None:
        for i, label in enumerate(SOURCES):
            for p, parent in enumerate(names):
                row = dict.fromkeys(FIELDS)
                row.update(zip(fields, source[p, i]))
                out["_parents"].append(dict(**info, source=label, parent_id=parent, **row))
        for group in ("seen", "novel"):
            section = source[:, list(GROUPS[group])]
            for key, coefs in FACTORS.items():
                # Contrasts of per-source metrics. Do not apply RMS to the contrast.
                paired = np.einsum("psm,s->pm", section, coefs)
                lo, hi = bounds(weights, paired)
                for j, field in enumerate(fields):
                    out["_effects"].append(dict(**info, group=group, factor=key, metric=field,
                                                unit=unit(field, group), parents=PARENTS,
                                                delta=paired[:, j].mean(), lo=lo[j], hi=hi[j]))
    summaries = {}
    for group, sources in GROUPS.items():
        ix = index[:, list(sources)]
        tag = dict(**info, group=group, parents=PARENTS, pairs=ix.size//2, traces=ix.size, fixed=FIXED)
        runs = []
        for seed, z in scores.items():
            row = run_stats(z, ix)
            runs.append(row)
            if out is not None:
                out["_runs"].append(dict(**tag, seed=seed, **row))
        summary = dict(**tag, seeds=len(scores), friction_unit=unit("friction_mae", group))
        for key in runs[0]:
            v = [r[key] for r in runs]
            summary[key] = None if v[0] is None else (
                np.max(v) if key.endswith("_worst") or key.startswith("worst_") else np.mean(v))
        parents = source[:, list(sources)].mean(1)
        lo, hi = bounds(weights, parents)
        for j, field in enumerate(FIELDS):
            if field in fields:
                require(abs(summary[field] - parents[:, j].mean()) < 1e-9, "wrong parent aggregation")
            summary[field+"_lo"] = lo[j] if field in fields else None
            summary[field+"_hi"] = hi[j] if field in fields else None
        summaries[group] = summary, parents
        if out is not None:
            out[""].append(summary)
    if out is not None and view == "nominal":
        print(model, "novel regret", summaries["novel"][0]["regret"],
              "seen friction MAE", summaries["seen"][0]["friction_mae"], flush=True)
    return summaries


def compare(first, ref, pairs, weights):
    for model, baseline in pairs:
        for view in VIEWS:
            for group in GROUPS:
                a, xa = first[model, view][group]
                b, xb = ref[baseline, view][group]
                n = min(xa.shape[-1], xb.shape[-1])
                delta = xa[:, :n]-xb[:, :n]
                lo, hi = bounds(weights, delta)
                for j, key in enumerate(FIELDS[:n]):
                    diff = delta[:, j]
                    yield dict(view=view, group=group, model=model, reference=baseline, metric=key,
                               unit=unit(key, group), parents=PARENTS, result=a[key], baseline=b[key],
                               delta=diff.mean(), lo=lo[j], hi=hi[j],
                               gain_pct=-100*diff.mean()/b[key] if b[key]>1e-9 else None,
                               p95_delta=a[key+"_p95"]-b[key+"_p95"],
                               worst_delta=a[key+"_worst"]-b[key+"_worst"],
                               parents_better=np.sum(diff < -1e-9), parents_tied=np.sum(np.abs(diff)<=1e-9),
                               parents_worse=np.sum(diff > 1e-9))


def score(active, rows, names, index, reference, stop, checks, counts):
    require({r["fixed"] for r in csv_rows("matched_score_cal.csv")} == {FIXED}, "fixed reference drift")
    truth = labels(rows, stop)
    weights = bootstrap()
    out = {k: [] for k in ("", "_runs", "_parents", "_effects")}
    out["_checks"] = list(checks.values())
    def collect(role, models, destination):
        result = {}
        for m, seeds in models.items():
            data = {}
            for s in seeds:
                check, values, _ = scan(DATA/role, m, s, reference, stop, truth)
                require(dict(panel=role, **check) == checks[role, m, s], "predictions changed after lock")
                data[s] = values
            for view in VIEWS:
                result[m, view] = aggregate(destination, view, m, names, index, data, weights)
        return result
    if active:
        base = collect("pred", ZERO, None)
        current = collect("active", ACTIVE, out)
        pairs = [("both", m) for m in ACTIVE if m != "both"]
        versus = [(m, m if m in ZERO else "both") for m in ACTIVE]
        out["_vs_zero"] = list(compare(current, base, versus, weights))
        out["_probes"] = counts
    else:
        current = collect("pred", MODEL_SEEDS, out)
        pairs = COMPARE
    out["_comparisons"] = list(compare(current, current, pairs, weights))
    return out, weights


def write_tables(prefix, out, weights):
    # Integer multiplicities let MATLAB replay PCG64 draws from public data.
    path = OUT / "orth_draws.csv"
    counts = np.rint(weights*PARENTS).astype(int)
    if path.exists():
        require(np.array_equal(np.loadtxt(path, delimiter=",", skiprows=1), counts), "draw table differs")
    else:
        header = ",".join(f"p{i+1:02d}" for i in range(PARENTS))
        np.savetxt(path, counts, fmt="%d", delimiter=",", header=header, comments="")
    for suffix, records in out.items():
        file = OUT / f"{prefix}{suffix}.csv"
        with file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
        print(file.name, len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-inputs", action="store_true", help="verify without labels (default)")
    action.add_argument("--score", action="store_true", help="open labels only after digest match")
    parser.add_argument("--active", action="store_true", help="evaluate probes versus zero calibration")
    parser.add_argument("--expect", help="SHA-256 recorded before scoring")
    args = parser.parse_args()
    if args.score and not args.expect:
        parser.error("--score requires --expect and the preflight SHA-256")
    rows, names, index, reference, stop = inputs()
    checks, signature, counts = preflight(args.active, reference, stop, index)
    require(args.expect is None or signature == args.expect, "frozen digest mismatch")
    if args.score:
        result, weights = score(args.active, rows, names, index, reference, stop, checks, counts)
        write_tables("active_score" if args.active else "orth_score", result, weights)


if __name__ == "__main__":
    main()
