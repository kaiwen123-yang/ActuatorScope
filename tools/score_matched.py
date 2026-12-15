"""AS-010V. Validate frozen forecasts before reading any new simulation responses."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DATA = ROOT / "local/new_conditions"
CACHE = ROOT / "local/matched"
VIEWS = ("nominal", "stress")
REPS = (5101, 5102, 5103)
MODELS = dict(direct=REPS, residual=REPS, paired=REPS, kernel=(0,), driver=(0,),
              kn=REPS, nk=REPS, kr=REPS)
FUSIONS = {"kn": ("kernel", "paired"), "nk": ("paired", "kernel"),
           "kr": ("kernel", "residual")}
COMPARE = (("kn", "kernel"), ("kn", "paired"), ("kn", "residual"), ("kn", "kr"),
           ("paired", "residual"), ("nk", "paired"), ("residual", "direct"),
           ("residual", "driver"))
BRANCHES = ("original", "small+", "small-", "cross+", "cross-", "smooth+", "smooth-",
            "flat+", "flat-")
NBOOT = 2000
BOOT_SEED = 92026
TOL_RAD = 1e-6
WORSE_MRAD = 1e-7
ENDPOINTS = ("q0", "q_all", "effect", "regret")


def require(test, message):
    if not test:
        raise ValueError(message)


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def digest(a, dtype="<f8"):
    return sha256(np.asarray(a, dtype=dtype).tobytes(order="C")).hexdigest()


def csv_rows(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def samples(split, field, rows):
    kind = {"plan": "inputs", "q": "labels"}[field]
    file = DATA / f"{split}_{kind}.mat"
    raw = loadmat(file, variable_names=[field])[field]
    require(raw.shape == (200, len(rows), 9) and np.isfinite(raw).all(), f"{split} invalid {field}")
    value = raw.transpose(1, 2, 0).astype(float)
    for a, row in zip(value, rows):
        # MATLAB SHA-256 covers the 200 x 9 matrix in single-precision column order.
        require(digest(a, "<f4") == row[field + "_sha256"], f"{row['trace_id']} {field} SHA")
    return value


def manifest():
    records = csv_rows("new_conditions_manifest.csv")
    require({r["split"] for r in records} == {"cal", "confirm"}, "incorrect splits")
    folds = {}
    for split in ("cal", "confirm"):
        rows = sorted((r for r in records if r["split"] == split), key=lambda r: int(r["local_column"]))
        require([int(r["local_column"]) for r in rows] == list(range(1, len(rows)+1)),
                f"{split} non-contiguous local_column")
        require(len({r["trace_id"] for r in rows}) == len(rows), f"{split} duplicate trace")
        require({r["domain"] for r in rows} == {"id", "ood"}, f"{split} domain")
        for domain in ("id", "ood"):
            n = 24 if split == "cal" else 48
            group = [r for r in rows if r["domain"] == domain]
            require(len(group) == 4*n and len({r["parent_id"] for r in group}) == n,
                    f"{split} {domain} incomplete")
        folds[split] = rows
    for field in ("parent_id", "trace_id", "pair_id", "seed", "obs_seed", "plan_sha256"):
        a, b = ({r[field] for r in rows} for rows in folds.values())
        require("" not in (a | b) and not (a & b), f"missing/overlapping {field}")
    old = csv_rows("continuous_manifest.csv")
    for field in ("parent_id", "pair_id", "trace_id", "past_sha256", "stress_sha256", "command_sha256"):
        require({r[field] for r in old}.isdisjoint(r[field] for r in records), f"v3 reuse {field}")
    seeds = lambda entries: {r[key] for r in entries for key in ("seed", "obs_seed")}
    require(len(seeds(records)) == 288 and seeds(old).isdisjoint(seeds(records)), "v3 seed overlap")
    plans = {r["plan_sha256"] for r in csv_rows("new_conditions_branches.csv")}
    require(len(plans) == 1296 and plans.isdisjoint(r["plan_sha256"] for r in old), "v3 plan overlap")
    return folds


def groups(rows, domain):
    """Index by manifest identity rather than by file order or row adjacency."""
    keep = [i for i, row in enumerate(rows) if domain in ("all", row["domain"])]
    parent, pid = np.unique([rows[i]["parent_id"] for i in keep], return_inverse=True)
    pairs = {}
    for i in keep:
        row = rows[i]
        key = (row["parent_id"], row["domain"], row["moving"], row["pair_id"])
        pairs.setdefault(key, []).append(i)
    require(all(len(g) == 2 and {rows[i]["member"] for i in g} == {"A", "B"}
                for g in pairs.values()), "incomplete A/B pair")
    require(np.all(np.bincount(pid) == 4), f"{domain} incomplete four-member parent")
    moving = np.array([int(rows[i]["moving"]) for i in keep])
    require(np.all(np.isin(moving, [0, 1])) and np.all(np.bincount(pid, moving) == 2),
            "unbalanced starts")
    return (np.array(keep), parent, np.asarray(keep)[np.argsort(pid)].reshape(-1, 4),
            np.array(list(pairs.values())), moving.astype(bool))


def prefix(plan, rows, split, held=False):
    # When the first difference is at zero-based index b, the first b+1
    # responses must agree. Infer b per trajectory, including rounded inputs.
    changed = plan[:, 1:] != plan[:, :1]
    require(changed.any(axis=-1).all(), "unchanged candidate duplicates original")
    stop = changed.argmax(axis=-1) + 1
    require((stop < 200).all(), "empty effective interval")
    source = "new_held_source.csv" if held else "new_conditions_branches.csv"
    probes = [r for r in csv_rows(source) if r["split"] == split]
    mapping = {(r["parent_id"], int(r["index"])): r for r in probes}
    require(len(mapping) == len(probes) == 9 * len(rows) // 4, "branch manifest size")
    for i, row in enumerate(rows):
        for k, name in enumerate(BRANCHES):
            r = mapping[row["parent_id"], k+1]
            require(r["branch"] == name and row["domain"] == r["domain"] and
                    digest(plan[i, k], "<f4") == r["plan_sha256"], "branch identity")
            if k:
                require(stop[i, k-1] == int(r["unchanged_ms"]) == int(r["shared_ms"])+1,
                        f"wrong response clock for {name}")
    return np.arange(200) < stop[:, :, None]


def prefix_max(a, mask):
    return np.max(np.abs(a[..., 1:, :] - a[..., :1, :]), where=mask, initial=0.)


def read_prediction(split, model, seed, plan):
    stem = f"{model}_{seed}"
    with np.load(CACHE / split / (stem + ".npz"), allow_pickle=False) as f:
        pred, choice = f["qhat"].astype(float), f["choice"]
    require(pred.shape == (2, *plan.shape) and np.isfinite(pred).all(), f"{stem} qhat")
    require(choice.shape == pred.shape[:2] and np.issubdtype(choice.dtype, np.integer),
            f"{stem} choice shape/type")
    picked = rms(pred - plan[None, :, :1]).argmin(-1)
    require(np.array_equal(picked, choice), f"{stem} inconsistent choices")
    return pred, choice


def preflight(split, rows, held=False):
    plan = samples(split, "plan", rows)
    mask = prefix(plan, rows, split)
    if held:
        # Reconstruct the held commands from inputs without opening *_held.mat.
        executed = plan[..., (np.arange(200) // 17) * 17]
        held_mask = prefix(executed, rows, split, held=True)
        b = mask.sum(-1)-1
        require(np.array_equal(held_mask.sum(-1), 17*((b+16)//17)+1), "held prefix mismatch")
        mask = held_mask
    for domain in ("all", "id", "ood"):
        groups(rows, domain)
    expected = {f"{m}_{s}.npz" for m in MODELS for s in MODELS[m]}
    files = {p.name for p in (CACHE / split).glob("*.npz")}
    require(expected and expected == files, f"{split} prediction list differs {files ^ expected}")
    keys = {}
    for model, seeds in MODELS.items():
        for seed in seeds:
            pred, choice = read_prediction(split, model, seed, plan)
            peak = prefix_max(pred, mask)
            require(peak < TOL_RAD, f"{split} {model}_{seed} prefix drift {peak:g} rad")
            fusion_error = None
            if model in FUSIONS:
                def component(name):
                    source = 0 if MODELS[name] == (0,) else seed
                    return read_prediction(split, name, source, plan)[0]
                f, g = FUSIONS[model]
                base = component(f)[:, :, :1]
                effect = component(g)
                fusion_error = np.max(np.abs(pred - (base + (effect - effect[:, :, :1]))))
                require(fusion_error < TOL_RAD, f"{model}_{seed} fusion identity")
            keys[model, seed] = dict(qhat_sha256=digest(pred), choice_sha256=digest(choice, "<i8"),
                                     max_prefix_rad=peak, max_fusion_error_rad=fusion_error)
    receipt = "".join(f"{m},{s},{r['qhat_sha256']},{r['choice_sha256']}\n"
                      for (m, s), r in sorted(keys.items()))
    print(f"{split}: {len(keys)} forecasts, {len(rows)} traces, {2*len(keys)*len(rows)} choices checked")
    print(f"{split} frozen prediction SHA-256 {sha256(receipt.encode()).hexdigest()}")
    return plan, mask, keys


def metrics(pred, choice, q, costs, mask, fixed):
    """Per-trace scores, rad to mrad. Equal branch weights after time RMS."""
    err = 1000. * (pred - q)
    q_err = rms(err)
    eff = err[:, 1:] - err[:, :1]
    lengths = (~mask).sum(-1)
    active = np.sqrt(np.sum(eff**2, where=~mask, axis=-1) / lengths)
    selected = costs[np.arange(len(q)), choice]
    regret = selected - costs.min(axis=1)
    change = selected - costs[:, 0]
    values = {f"q0_{t}": rms(err[:, 0, :t]) for t in (20, 50, 100)}
    values.update(q0=q_err[:, 0], q_all=q_err.mean(-1), effect=active.mean(-1),
                  regret=regret, cost=selected, original_regret=costs[:, 0]-costs.min(axis=1),
                  fixed_regret=costs[:, fixed]-costs.min(axis=1), delta_original=change,
                  delta_fixed=selected-costs[:, fixed], worse_original=(change > WORSE_MRAD),
                  worse_fixed=(selected > costs[:, fixed]+WORSE_MRAD),
                  keep_original=(choice == 0), best=(regret <= WORSE_MRAD))
    return values, q_err, active


def percentile(x):
    return np.sort(x)[int(np.ceil(.95*len(x)))-1]


def seed_row(z, group, rows):
    keep, _, _, pairs, _ = group
    summary = {k: v[keep].mean() for k, v in z.items()}
    for k in ENDPOINTS:
        summary[k + "_p95"] = percentile(z[k][pairs].mean(1))
    for k in (*ENDPOINTS, "delta_original"):
        idx = keep[z[k][keep].argmax()]
        summary["worst_"+k] = z[k][idx]
        summary["trace_"+k] = rows[idx]["trace_id"]
    return summary


def interval(draws):
    return np.quantile(draws, [.025, .975], axis=0)


def summarize(split, rows, fixed, values, branches):
    summary, parents, comparisons, runs = [], [], [], []
    for domain in ("all", "id", "ood"):
        group = groups(rows, domain)
        keep, names, by_parent, pairs, moving = group
        # Keep the ID/OOD mix fixed in the pooled estimate. Reuse the same
        # paired parent draws across all methods and both observation profiles.
        strata = np.array([rows[idx[0]]["domain"] for idx in by_parent])
        draws = []
        for j, label in enumerate(("id", "ood")):
            ids = np.flatnonzero(strata == label)
            if len(ids):
                rng = np.random.default_rng(BOOT_SEED+j)
                draws.append(rng.choice(ids, size=(NBOOT, len(ids)), replace=True))
        draws = np.concatenate(draws, axis=1)
        for view in VIEWS:
            paired, boot, averages = {}, {}, {}
            subset = dict(split=split, domain=domain, view=view, parents=len(names),
                          pairs=len(pairs), traces=len(keep), fixed=BRANCHES[fixed])
            for model, seeds in MODELS.items():
                per_seed = []
                for seed in seeds:
                    z = values[model, seed, view]
                    stats = seed_row(z, group, rows)
                    per_seed.append(stats)
                    runs.append(dict(**subset, model=model, seed=seed, **stats,
                                     worse_original_count=z["worse_original"][keep].sum(),
                                     worse_fixed_count=z["worse_fixed"][keep].sum()))

                avg = dict(**subset, model=model, seeds=len(seeds))
                for k in per_seed[0]:
                    if k.startswith("trace_"):
                        continue
                    replicates = [r[k] for r in per_seed]
                    if k.startswith("worst_"):
                        worst = int(np.argmax(replicates))
                        trace = k.replace("worst_", "trace_")
                        avg[k] = replicates[worst]
                        avg[trace] = per_seed[worst][trace]
                        avg[k+"_seed"] = seeds[worst]
                    else:
                        avg[k] = np.mean(replicates)
                        if k in ENDPOINTS:
                            avg[k+"_seed_sd"] = np.std(replicates, ddof=1) if len(seeds)>1 else None
                # Seed averaging is performed on scores after separate choices.
                # Resample complete parents with all four members still together.
                point = np.mean([np.column_stack([values[model, s, view][k] for k in ENDPOINTS])
                                 for s in seeds], axis=0)
                paired[model] = point[by_parent].mean(1)
                boot[model] = paired[model][draws].mean(1)
                lo, hi = interval(boot[model])
                for j, key in enumerate(ENDPOINTS):
                    require(abs(avg[key] - paired[model][:, j].mean()) < 1e-9,
                            f"{model} parent aggregation failed")
                    avg[key+"_lo"], avg[key+"_hi"] = lo[j], hi[j]
                    avg[key+"_rest"] = point[keep[~moving], j].mean()
                    avg[key+"_moving"] = point[keep[moving], j].mean()
                summary.append(avg)
                averages[model] = avg
                if domain != "all":
                    for name, scores in zip(names, paired[model]):
                        parents.append(dict(split=split, domain=domain, view=view, model=model,
                                            parent_id=name, **dict(zip(ENDPOINTS, scores))))
                if domain == "all" and view == "nominal":
                    print(f"{split} {model} all nominal q_all={avg['q_all']:.6g} "
                          f"regret={avg['regret']:.6g} mrad")

            for model, ref in COMPARE:
                delta = paired[model] - paired[ref]
                lo, hi = interval(boot[model] - boot[ref])
                for j, key in enumerate(ENDPOINTS):
                    v = delta[:, j]
                    baseline = paired[ref][:, j].mean()
                    p95_delta = averages[model][key+"_p95"] - averages[ref][key+"_p95"]
                    worst_delta = averages[model]["worst_"+key] - averages[ref]["worst_"+key]
                    comparisons.append(dict(**subset, model=model, reference=ref, metric=key,
                                            baseline=baseline, delta=v.mean(), lo=lo[j], hi=hi[j],
                                            p95_delta=p95_delta, worst_delta=worst_delta,
                                            gain_pct=-100*v.mean()/baseline if baseline>1e-9 else None,
                                            parents_better=np.sum(v < -1e-9),
                                            parents_tied=np.sum(np.abs(v) <= 1e-9),
                                            parents_worse=np.sum(v > 1e-9)))
    return {"": summary, "_runs": runs, "_parents": parents, "_comparisons": comparisons,
            "_branches": branches}


def held_labels(split, rows, plan):
    data = loadmat(DATA / f"{split}_held.mat", variable_names=["plan", "q"])
    held, q = (data[k].transpose(1, 2, 0).astype(float) for k in ("plan", "q"))
    require(q.shape == plan.shape and np.isfinite(q).all(), "held response dimensions/values")
    require(np.array_equal(held, plan[..., (np.arange(200)//17)*17]), "held plan differs")
    index = {(r["parent_id"], int(r["index"])): r for r in csv_rows("new_held_source.csv")
             if r["split"] == split}
    for parent in {r["parent_id"] for r in rows}:
        cols = [i for i, r in enumerate(rows) if r["parent_id"] == parent]
        for k in range(9):
            key = index[parent, k+1]["q_sha256"]
            require(digest(q[cols, k], "<f4") == key, f"held response SHA {parent} {k+1}")
    return q


def primary_fixed(locked):
    """Reuse the original cal winner. Never reselect on the held responses."""
    for split, (_, _, keys) in locked.items():
        old = csv_rows(f"matched_score_{split}_checks.csv")
        require(len(old) == len(keys), "incomplete primary record")
        for row in old:
            expected = keys[row["model"], int(row["seed"])]
            require(all(row[k] == expected[k] for k in ("qhat_sha256", "choice_sha256")),
                    "predictions or choices changed since the primary panel")
    fixed = {r["fixed"] for r in csv_rows("matched_score_cal.csv")}
    require(len(fixed) == 1, "primary fixed choice missing")
    return BRANCHES.index(fixed.pop())


def evaluate(split, rows, inputs, fixed=None, held=False):
    plan, mask, keys = inputs
    q = held_labels(split, rows, plan) if held else samples(split, "q", rows)
    require(prefix_max(q, mask) == 0., f"{split} simulator response before command")
    costs = 1000. * rms(q - plan[:, :1])
    if split == "cal" and not held:
        fixed = int(costs.mean(0).argmin())
    require(fixed is not None, "calibration must select the fixed reference first")
    lengths = (~mask).sum(-1)
    true_delta = 1000. * (q[:, 1:] - q[:, :1])
    true_effect = np.sqrt(np.sum(true_delta**2, where=~mask, axis=-1) / lengths)
    values, branches, checks = {}, [], []
    for (model, seed), key in keys.items():
        pred, choice = read_prediction(split, model, seed, plan)
        require(digest(pred) == key["qhat_sha256"] and digest(choice, "<i8") == key["choice_sha256"],
                f"{model}_{seed} changed since preflight")
        checks.append(dict(split=split, model=model, seed=seed, choices=choice.size,
                           prefix_checks=choice.size*8, **key))
        for view, f, selected in zip(VIEWS, pred, choice):
            z, err, active = metrics(f, selected, q, costs, mask, fixed)
            values[model, seed, view] = z
            for k, name in enumerate(BRANCHES):
                j = k-1
                branches.append(dict(split=split, view=view, model=model, seed=seed, branch=name,
                                     traces=len(rows), selected=np.sum(selected == k),
                                     mean_actual_cost=costs[:, k].mean(),
                                     q_rmse=err[:, k].mean(),
                                     min_ticks=lengths[:, j].min() if k else None,
                                     max_ticks=lengths[:, j].max() if k else None,
                                     true_effect=true_effect[:, j].mean() if k else None,
                                     effect=active[:, j].mean() if k else None))
    tables = summarize(split, rows, fixed, values, branches)
    tables["_checks"] = checks
    return tables, fixed


def write_tables(split, tables, held):
    tag = "matched_held" if held else "matched_score"
    for suffix, records in tables.items():
        path = OUT / f"{tag}_{split}{suffix}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["panel", *records[0]], lineterminator="\n")
            writer.writeheader()
            writer.writerows(dict(panel=tag, **r) for r in records)
        print(path.name, len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="check both folds without labels (default)")
    mode.add_argument("--score", action="store_true", help="read both label sets and write separate score tables")
    parser.add_argument("--held", action="store_true", help="audit execution with commands held for 17 ms")
    args = parser.parse_args()
    folds = manifest()
    # All model, seed, choice, clock and combination checks precede any label read.
    locked = {s: preflight(s, rows, args.held) for s, rows in folds.items()}
    if args.score:
        fixed = primary_fixed(locked) if args.held else None
        cal, fixed = evaluate("cal", folds["cal"], locked["cal"], fixed, args.held)
        confirm, _ = evaluate("confirm", folds["confirm"], locked["confirm"], fixed, args.held)
        write_tables("cal", cal, args.held)
        write_tables("confirm", confirm, args.held)


if __name__ == "__main__":
    main()
