"""AS-010MV. Check frozen forecasts on matched source changes before scoring.

Default and --check-inputs read the confirmation inputs and forecasts only.
--score also opens confirm_labels.mat and writes results/mm_score*.csv.
"""
import argparse
import csv
import re
from hashlib import sha256

import numpy as np
from scipy.io import loadmat

from score_joint import FIXED, METRICS, PARENTS, bootstrap, ci, contrast, describe
from score_latents import FIELDS, UNITS
from score_matched import (BRANCHES, OUT, ROOT, REPS, TOL_RAD, VIEWS, csv_rows,
                           digest, interval, metrics, prefix_max, require, rms)

DATA = ROOT / "local/mismatch"
CACHE = DATA / "pred"
SOURCES = ("base", "offset", "unseen", "combo")
GROUPS = {"novel": (2, 3), "seen": (0, 1), "all": (0, 1, 2, 3),
          **{name: (i,) for i, name in enumerate(SOURCES)}}
N = 768
MODELS = dict(gray2=(0,), gray6=(0,), wide2=(0,), wide6=(0,), kernel=(0,),
              na=REPS, naid=REPS, gru=REPS, full=REPS, noinfo=REPS, nores=REPS, noadapt=REPS)
NO_ESTIMATE = {"na", "kernel"}
COMPARE = [("full", m) for m in MODELS if m != "full"] + [("wide2", "gray2"), ("wide6", "gray6")]


def layout(rows, sources):
    names = sorted({r["parent_id"] for r in rows})
    index = np.full((len(names), len(sources), 2, 2), -1, dtype=int)
    for i, r in enumerate(rows):
        pos = names.index(r["parent_id"]), sources.index(r["source"]), int(r["moving"]), \
            ("A", "B").index(r["member"])
        require(i+1 == int(r["local_column"]) and pos[2] in (0, 1) and index[pos] == -1, "bad trace key")
        index[pos] = i
    require(len(rows) == N == index.size and (index >= 0).all(), "incomplete parent cross")
    pair = np.array([r["pair_id"] for r in rows])[index]
    require(np.array_equal(pair[..., 0], pair[..., 1]) and np.unique(pair).size == N//2,
            "invalid A/B pair")
    require(len({r["trace_id"] for r in rows}) == N, "duplicate trace ID")
    for ix in index:
        for key in ("seed", "obs_seed", "plan_sha256", "ratio", "friction_scale", "hz"):
            require(len({rows[i][key] for i in ix.ravel()}) == 1, f"unmatched {key}")
    return names, index


def inputs():
    manifest = csv_rows("mismatch_manifest.csv")
    require(len(manifest) == N*2, "unexpected manifest length")
    def split(name):
        return sorted((r for r in manifest if r["split"] == name), key=lambda r: int(r["local_column"]))
    tr, rows = split("train"), split("confirm")
    train_names, _ = layout(tr, SOURCES[:2])
    names, index = layout(rows, SOURCES)
    require(set(names).isdisjoint(train_names), "training and confirmation parents overlap")
    for field in ("trace_id", "pair_id", "plan_sha256"):
        require({r[field] for r in rows}.isdisjoint(r[field] for r in tr), f"reused {field}")
    seeds = {r[k] for r in manifest for k in ("seed", "obs_seed")}
    require(len(seeds) == 2*(len(names)+len(train_names)), "seed overlap")
    probes = csv_rows("mismatch_branches.csv")
    held_out = [r for r in probes if r["split"] == "confirm"]
    lookup = {(r["parent_id"], int(r["index"])): r for r in held_out}
    require(len(lookup) == len(held_out) == PARENTS*9, "incomplete branch manifest")
    raw = loadmat(DATA / "confirm_inputs.mat", variable_names=["past", "stress", "plan"])
    for key in ("past", "stress"):
        x = raw.pop(key)
        require(x.shape == (200, 8, N) and np.isfinite(x).all(), f"invalid {key}")
        for i, r in enumerate(rows):
            require(digest(x[:, :, i].T, "<f4") == r[key+"_sha256"], f"invalid {key} hash")
    plan = raw["plan"].transpose(1, 2, 0)
    require(plan.shape == (N, 9, 200) and np.isfinite(plan).all(), "plan shape or value")
    for i, r in enumerate(rows):
        require(digest(plan[i], "<f4") == r["plan_sha256"], f"plan SHA at {i+1}")
    # Only commands sent at 0,17,...,187 reach the drive, one tick later.
    stop = np.empty((N, 8), int)
    for p, parent in enumerate(names):
        ix = index[p].ravel()
        original = plan[ix[0]]
        held = original[:, (np.arange(200)//17)*17]
        for k, branch in enumerate(BRANCHES):
            meta = lookup[parent, k+1]
            require(meta["branch"] == branch and digest(original[k], "<f4") == meta["raw_plan_sha256"]
                    and digest(held[k], "<f4") == meta["plan_sha256"], f"plan identity {parent} {branch}")
            if k:
                moved = np.flatnonzero(held[k] != held[0])
                require(len(moved) and moved[0] < 199, "empty effective window")
                b = int(moved[0])
                require(b == int(meta["shared_ms"]) and b+1 == int(meta["unchanged_ms"]), "branch clock")
                stop[ix, k-1] = b+1
    return rows, names, index, plan[:, 0].astype(float), stop


def read_labels(rows, stop):
    labels = loadmat(DATA / "confirm_labels.mat", variable_names=["q", "state"])
    q = labels["q"].transpose(1, 2, 0).astype(float)
    state = labels["state"].astype(float)
    require(q.shape == (N, 9, 200) and state.shape == (N, 5), "response dimensions")
    require(np.isfinite(q).all() and np.isfinite(state).all(), "nonfinite response")
    require(prefix_max(q, np.arange(200) < stop[..., None]) == 0., "premature source response")
    for i, row in enumerate(rows):
        require(digest(q[i], "<f4") == row["q_sha256"] and digest(state[i], "<f4") == row["state_sha256"],
                f"label SHA at {i+1}")
    theta = np.array([[float(r[k]) for k in ("ratio", "friction_scale", "hz")] for r in rows])
    require(np.isfinite(theta).all(), "nonfinite source settings")
    return q, np.column_stack((state, theta))


def read_prediction(model, seed, reference, stop, need_estimate):
    stem = f"{model}_{seed}"
    with np.load(CACHE / f"{stem}.npz", allow_pickle=False) as archive:
        f, choice = archive["qhat"], archive["choice"]
        estimate = archive["estimate"].astype(float) if need_estimate else None
    require(f.shape == (2, N, 9, 200) and np.isfinite(f).all(), f"{stem} qhat")
    require(choice.shape == (2, N) and np.issubdtype(choice.dtype, np.integer), f"{stem} choices")
    if need_estimate:
        require(estimate.shape == (2, N, 8) and np.isfinite(estimate).all(), f"{stem} estimate")
    mask = np.arange(200) < stop[..., None]
    fingerprint, peak = sha256(), 0.
    for pred, selected in zip(f, choice):
        y = np.ascontiguousarray(pred, dtype="<f8")
        fingerprint.update(y)
        require(np.array_equal(rms(y-reference[:, None]).argmin(-1), selected), f"{stem} choice mismatch")
        peak = max(peak, prefix_max(y, mask))
    require(peak < TOL_RAD, f"{stem} prefix violation {peak:g} rad")
    record = dict(model=model, seed=seed, choices=choice.size, prefix_checks=choice.size*8,
                  max_prefix_rad=peak, qhat_sha256=fingerprint.hexdigest(), choice_sha256=digest(choice, "<i8"),
                  estimate_sha256=digest(estimate) if need_estimate else "")
    return record, f, choice, estimate


def preflight(models, no_estimate, reference, stop):
    entries = [(m, s) for m in models for s in models[m]]
    require(entries, "no registered models")
    records = {}
    for model, seed in entries:
        records[model, seed] = read_prediction(model, seed, reference, stop, model not in no_estimate)[0]
    text = "".join(f"{m},{s},{r['qhat_sha256']},{r['choice_sha256']},{r['estimate_sha256']}\n"
                   for (m, s), r in sorted(records.items()))
    signature = sha256(text.encode()).hexdigest()
    print(f"{len(records)} frozen runs, {sum(r['choices'] for r in records.values())} checked choices")
    print("AS-010MV SHA-256", signature, flush=True)
    return records, signature


def evaluate(f, choice, estimate, q, state, reference, stop):
    """Compute errors separately for each seed, trajectory and observation profile."""
    costs = 1000*rms(q-reference[:, None])
    mask = np.arange(200) < stop[..., None]
    values = {}
    for i, view in enumerate(VIEWS):
        pred = f[i].astype(float)
        z, _, _ = metrics(pred, choice[i], q, costs, mask, BRANCHES.index(FIXED))
        for t in (20, 50):
            z[f"q_all_{t}"] = 1000*rms(pred[..., :t]-q[..., :t]).mean(1)
        err = estimate[i]-state if estimate is not None else None
        values[view] = z, err
    return values


def estimate_fields(group):
    for j, field in enumerate(FIELDS):
        note = "cut_state" if j<5 else "source_setting"
        if field == "friction":
            note = "same_law"
            if group in ("unseen", "combo", "novel"):
                note = "effective_scale"
            elif group == "all":
                note = "mixed_laws"
        yield j, dict(field=field, unit=UNITS[j], interpretation=note)


def aggregate_estimates(out, tag, idx, errors, weights):
    # Avoid cancellation: take absolute errors before averaging over the seeds.
    summaries = []
    for seed, err in errors.items():
        e = err[idx]  # parent x source x start x member x field
        summary = np.stack([np.abs(e).mean((1, 2, 3)), e.mean((1, 2, 3))], -1)
        summaries.append(summary)
        for j, info in estimate_fields(tag["group"]):
            out["_estimate_runs"].append(dict(**tag, seed=seed, **info,
                                               mae=summary[:, j, 0].mean(), bias=summary[:, j, 1].mean()))
    pooled = np.mean(summaries, axis=0)
    mae = pooled[..., 0]
    lo, hi = interval(np.einsum("bp,pm->bm", weights, mae))
    for j, info in estimate_fields(tag["group"]):
        out["_estimates"].append(dict(**tag, **info, seeds=len(errors), mae=mae[:, j].mean(),
                                      lo=lo[j], hi=hi[j], bias=pooled[:, j, 1].mean()))
    return mae


def aggregate(out, rows, names, index, model, view, data, weights):
    scores = {s: d[view][0] for s, d in data.items()}
    errors = {s: d[view][1] for s, d in data.items() if d[view][1] is not None}
    require(len(errors) in (0, len(scores)), "inconsistent estimate availability")
    point = np.mean([np.column_stack([r[k] for k in METRICS]) for r in scores.values()], axis=0)
    grouped = {}
    for group, sources in GROUPS.items():
        idx = index[:, list(sources)]
        info = dict(model=model, view=view, group=group)
        for seed, z in scores.items():
            out["_runs"].append(dict(**info, seed=seed, **describe(rows, idx, {seed: z}),
                                     worse_original_count=z["worse_original"][idx].sum(),
                                     worse_fixed_count=z["worse_fixed"][idx].sum()))
        summary = describe(rows, idx, scores)
        parent = point[idx].mean((1, 2, 3))
        lo, hi = ci(weights, parent)
        for j, k in enumerate(METRICS):
            require(np.isclose(summary[k], parent[:, j].mean(), atol=1e-9, rtol=0), "parent mismatch")
            summary[k+"_lo"], summary[k+"_hi"] = lo[j], hi[j]
            summary[k+"_rest"] = point[idx[:, :, 0], j].mean()
            summary[k+"_moving"] = point[idx[:, :, 1], j].mean()
        out[""].append(dict(**info, **summary))
        for name, z in zip(names, parent):
            out["_parents"].append(dict(**info, parent_id=name, **dict(zip(METRICS, z))))
        tag = dict(**info, parents=PARENTS, traces=idx.size)
        mae = aggregate_estimates(out, tag, idx, errors, weights) if errors else None
        grouped[group] = (parent, summary, mae)
        if group == "novel" and view == "nominal":
            print(model, *(f"{a:.6g}" for a in parent.mean(0)), flush=True)

    base, offset, unseen, combo = (grouped[name][0] for name in SOURCES)
    for change, a, b in (("offset-base", base, offset), ("unseen-base", base, unseen),
                         ("combo-base", base, combo), ("combo-unseen", unseen, combo),
                         ("combo-offset", offset, combo),
                         ("interaction", offset-base, combo-unseen)):
        out["_sources"].extend(contrast(weights, a, b, view=view, model=model, change=change))
    return grouped


def compare(out, all_models, comparisons, weights):
    for view in VIEWS:
        for m, r in comparisons:
            for group in GROUPS:
                info = dict(view=view, group=group, model=m, reference=r)
                a, sa, ea = all_models[r, view][group]
                b, sb, eb = all_models[m, view][group]
                for row in contrast(weights, a, b, **info):
                    k = row["metric"]
                    row["p95_delta"] = sb[k+"_p95"]-sa[k+"_p95"]
                    row["worst_delta"] = sb["worst_"+k]-sa["worst_"+k]
                    row["gain_pct"] = -100*row["delta"]/row["baseline"] if row["baseline"]>1e-9 else None
                    out["_comparisons"].append(row)
                if ea is None or eb is None:
                    continue
                lo, hi = interval(np.einsum("bp,pm->bm", weights, eb-ea))
                for j, spec in estimate_fields(group):
                    out["_estimate_comparisons"].append(dict(**info, **spec, parents=PARENTS,
                        baseline=ea[:, j].mean(), result=eb[:, j].mean(),
                        delta=(eb-ea)[:, j].mean(), lo=lo[j], hi=hi[j]))


def score(rows, names, index, reference, stop, models, no_estimate, comparisons, frozen):
    require({r["fixed"] for r in csv_rows("matched_score_cal.csv")} == {FIXED}, "fixed branch mismatch")
    q, state = read_labels(rows, stop)
    out = {s: [] for s in ("", "_runs", "_parents", "_comparisons", "_sources",
                           "_estimates", "_estimate_runs", "_estimate_comparisons")}
    out["_checks"] = list(frozen.values())
    weights = bootstrap()
    results = {}
    print("novel nominal", *METRICS, "(mrad)")
    for model, seeds in models.items():
        data = {}
        for seed in seeds:
            record, f, choice, est = read_prediction(model, seed, reference, stop, model not in no_estimate)
            require(record == frozen[model, seed], f"{model}_{seed} changed after preflight")
            data[seed] = evaluate(f, choice, est, q, state, reference, stop)
            del f
        for view in VIEWS:
            results[model, view] = aggregate(out, rows, names, index, model, view, data, weights)
    compare(out, results, comparisons, weights)
    return out


def panel(args):
    models, no_estimate, comparisons = MODELS.copy(), NO_ESTIMATE.copy(), COMPARE.copy()
    for spec in args.extra:
        match = re.fullmatch(r"([a-zA-Z][a-zA-Z0-9_]*)=(\d+(?:,\d+)*)(:plain)?", spec)
        require(match and match[1] not in models, f"invalid or repeated extra model {spec}")
        seeds = tuple(map(int, match[2].split(",")))
        require(len(set(seeds)) == len(seeds), f"duplicate seeds {spec}")
        models[match[1]] = seeds
        if match[3]:
            no_estimate.add(match[1])
    for spec in args.compare:
        pair = tuple(spec.split(","))
        require(len(set(pair)) == len(pair) == 2 and set(pair) <= models.keys() and
                pair not in comparisons, f"invalid comparison {spec}")
        comparisons.append(pair)
    return models, no_estimate, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-inputs", action="store_true", help="preflight without labels (default)")
    group.add_argument("--score", action="store_true", help="open confirmation responses after preflight")
    parser.add_argument("--extra", action="append", default=[], metavar="MODEL=SEED[,SEED][:plain]",
                        help="register another frozen model, with :plain if it has no state estimates")
    parser.add_argument("--compare", action="append", default=[], metavar="MODEL,REFERENCE")
    parser.add_argument("--expect", help="require this aggregate preflight digest before label access")
    args = parser.parse_args()
    models, no_estimate, comparisons = panel(args)
    rows, names, index, reference, stop = inputs()
    frozen, signature = preflight(models, no_estimate, reference, stop)
    require(not args.expect or args.expect == signature, "frozen digest mismatch")
    if not args.score:
        return
    tables = score(rows, names, index, reference, stop, models, no_estimate, comparisons, frozen)
    prefix = "mm_score_extra" if args.extra or args.compare else "mm_score"
    for suffix, records in tables.items():
        file = OUT / f"{prefix}{suffix}.csv"
        with file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow({k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
        print(file.name, len(records))


if __name__ == "__main__":
    main()
