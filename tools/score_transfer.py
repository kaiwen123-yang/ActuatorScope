"""AS-010W. Frozen 17 ms transfer predictions on independent simulation parents.

Default and --check-inputs verify predictions without opening transfer_held.mat.
Only --score opens the held response file and writes results/transfer_score*.csv.
--previous instead evaluates the prior weights and writes results/previous_score*.csv.
"""
import argparse
import csv
from hashlib import sha256

import numpy as np
from scipy.io import loadmat

import score_matched as base
from score_matched import BRANCHES, MODELS, TOL_RAD, csv_rows, digest, require, rms

SPLIT = "transfer"
HOLD = np.arange(200) // 17 * 17
FIXED = "small-"


def inputs():
    rows = sorted(csv_rows("transfer_manifest.csv"), key=lambda r: int(r["local_column"]))
    require([int(r["local_column"]) for r in rows] == list(range(1, 385)), "column mismatch")
    require(all(r["split"] == SPLIT for r in rows), "transfer split")
    for domain, size in (("all", 96), ("id", 48), ("ood", 48)):
        _, parents, _, _, _ = base.groups(rows, domain)
        require(len(parents) == size, f"{domain} parent count")
    v3 = csv_rows("continuous_manifest.csv")
    old = v3 + csv_rows("new_conditions_manifest.csv")
    for key, n in (("parent_id", 96), ("pair_id", 192), ("trace_id", 384),
                   ("past_sha256", 384), ("stress_sha256", 384), ("command_sha256", 384)):
        values = {r[key] for r in rows}
        require(len(values) == n and values.isdisjoint(r[key] for r in old), f"duplicate {key}")
    def seeds(records):
        return {r[k] for r in records for k in ("seed", "obs_seed")}
    require(len(seeds(rows)) == 192 and seeds(rows).isdisjoint(seeds(old)), "seed overlap")
    raw = loadmat(base.DATA / "transfer_inputs.mat", variable_names=["past", "stress", "plan"])
    for field, shape in (("past", (200, 8, 384)), ("stress", (200, 8, 384)), ("plan", (200, 384, 9))):
        x = raw[field]
        require(x.shape == shape and np.isfinite(x).all(), f"{field} shape or non-finite")
        for i, r in enumerate(rows):
            matrix = x[:, i, :] if field == "plan" else x[:, :, i]
            require(digest(matrix.T, "<f4") == r[field+"_sha256"], f"{field} SHA {i+1}")
    plan = raw["plan"].transpose(1, 2, 0).astype(float)
    held = plan[..., HOLD]
    probes = csv_rows("transfer_branches.csv")
    lookup = {(r["parent_id"], int(r["index"])): r for r in probes}
    require(len(lookup) == len(probes) == 864, "branch count")
    earlier = v3 + csv_rows("new_conditions_branches.csv") + csv_rows("new_held_source.csv")
    hashes = {r[k] for r in probes for k in ("raw_plan_sha256", "plan_sha256")}
    require(len(hashes) == 1728 and hashes.isdisjoint(r["plan_sha256"] for r in earlier),
            "duplicate or reused plan")

    def first_difference(a):
        differs = a[:, 1:] != a[:, :1]
        require(np.all(differs.any(-1)), "non-original branch never changes")
        return differs.argmax(-1)

    shared = first_difference(held)
    require((shared < 199).all() and np.array_equal(shared, 17*((first_difference(plan)+16)//17)),
            "invalid held onset or empty scoring interval")
    for i, row in enumerate(rows):
        require(digest(plan[i, 0], "<f4") == row["base_plan_sha256"], "reference plan SHA")
        for k, name in enumerate(BRANCHES):
            meta = lookup[row["parent_id"], k+1]
            require(meta["split"] == SPLIT and meta["domain"] == row["domain"] and
                    meta["branch"] == name and digest(plan[i, k], "<f4") == meta["raw_plan_sha256"]
                    and digest(held[i, k], "<f4") == meta["plan_sha256"], "branch identity")
            b = shared[i, k-1] if k else 200
            require(int(meta["shared_ms"]) == b and int(meta["unchanged_ms"]) == min(200, b+1),
                    "held prefix clock")
    mask = np.arange(200) <= shared[:, :, None]
    return rows, plan, held, mask, lookup


def prediction(cache, model, seed, plan):
    name = f"{model}_{seed}.npz"
    with np.load(cache / name, allow_pickle=False) as data:
        f, chosen = data["qhat"].astype(float), data["choice"]
    require(f.shape == (2, *plan.shape) and np.isfinite(f).all(), f"{name} forecast shape or value")
    require(np.issubdtype(chosen.dtype, np.integer) and
            np.array_equal(chosen, rms(f - plan[None, :, :1]).argmin(-1)), f"{name} choice")
    return f, chosen


def preflight(cache, plan, mask):
    names = {f"{m}_{s}.npz" for m in MODELS for s in MODELS[m]}
    require({p.name for p in cache.glob("*.npz")} == names, "expected exactly 20 predictions")
    checks = {}
    for model, seeds in MODELS.items():
        for seed in seeds:
            f, picked = prediction(cache, model, seed, plan)
            peak = base.prefix_max(f, mask)
            require(peak < TOL_RAD, f"{model}_{seed} prefix drift {peak:g} rad")
            residual = None
            if model in base.FUSIONS:
                def component(source):
                    return prediction(cache, source, 0 if source == "kernel" else seed, plan)[0]
                a, b = base.FUSIONS[model]
                q0, q = component(a)[:, :, :1], component(b)
                residual = np.max(np.abs(f - (q0 + (q-q[:, :, :1]))))
                require(residual < TOL_RAD, f"{model}_{seed} fusion")
            checks[model, seed] = dict(split=SPLIT, model=model, seed=seed, choices=picked.size,
                                       prefix_checks=8*picked.size, qhat_sha256=digest(f),
                                       choice_sha256=digest(picked, "<i8"), max_prefix_rad=peak,
                                       max_fusion_error_rad=residual)
    receipt = "".join(f"{m},{s},{r['qhat_sha256']},{r['choice_sha256']}\n"
                      for (m, s), r in sorted(checks.items()))
    print(f"transfer: {len(checks)} forecasts, {len(plan)} histories, "
          f"{sum(r['choices'] for r in checks.values())} choices verified")
    print(cache.parent.name, "transfer frozen prediction SHA-256", sha256(receipt.encode()).hexdigest())
    return checks


def labels(rows, held, lookup, mask):
    data = loadmat(base.DATA / "transfer_held.mat", variable_names=["plan", "q"])
    require(np.array_equal(held, data["plan"].transpose(1, 2, 0)), "held execution mismatch")
    q = data["q"].transpose(1, 2, 0).astype(float)
    require(q.shape == held.shape and np.isfinite(q).all(), "invalid q")
    require(base.prefix_max(q, mask) == 0., "response precedes applied command")
    for i, r in enumerate(rows):
        require(digest(q[i], "<f4") == r["q_sha256"], f"trajectory q SHA {i+1}")
    for parent in {r["parent_id"] for r in rows}:
        cols = [i for i, r in enumerate(rows) if r["parent_id"] == parent]
        for k in range(9):
            require(digest(q[cols, k], "<f4") == lookup[parent, k+1]["q_sha256"], "branch q SHA")
    return q


def score(cache, tag, rows, plan, held, mask, lookup, checks):
    cal = csv_rows("matched_score_cal.csv")
    require({r["fixed"] for r in cal} == {FIXED}, "fixed choice differs from original calibration")
    fixed = BRANCHES.index(FIXED)
    q = labels(rows, held, lookup, mask)
    costs = 1000. * rms(q - plan[:, :1])  # Always the original 1 ms task reference.
    lengths = (~mask).sum(-1)
    actual = 1000. * (q[:, 1:] - q[:, :1])
    effects = np.sqrt(np.sum(actual**2, where=~mask, axis=-1) / lengths)
    values, branches = {}, []
    for (model, seed), record in checks.items():
        pred, choice = prediction(cache, model, seed, plan)
        require(record["qhat_sha256"] == digest(pred) and record["choice_sha256"] == digest(choice, "<i8"),
                f"{model}_{seed} changed after preflight")
        for view, f, picked in zip(base.VIEWS, pred, choice):
            z, err, active = base.metrics(f, picked, q, costs, mask, fixed)
            values[model, seed, view] = z
            for k, name in enumerate(BRANCHES):
                j = k-1
                branches.append(dict(split=SPLIT, view=view, model=model, seed=seed, branch=name,
                                     traces=len(rows), selected=np.sum(picked == k),
                                     mean_actual_cost=costs[:, k].mean(), q_rmse=err[:, k].mean(),
                                     min_ticks=lengths[:, j].min() if k else None,
                                     max_ticks=lengths[:, j].max() if k else None,
                                     true_effect=effects[:, j].mean() if k else None,
                                     effect=active[:, j].mean() if k else None))
    tables = base.summarize(SPLIT, rows, fixed, values, branches)
    tables["_checks"] = list(checks.values())
    for suffix, records in tables.items():
        path = base.OUT / f"{tag}{suffix}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["panel", *records[0]], lineterminator="\n")
            writer.writeheader()
            writer.writerows(dict(panel=tag, **r) for r in records)
        print(path.name, len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-inputs", action="store_true", help="verify without labels (default)")
    group.add_argument("--score", action="store_true", help="open transfer_held.mat after all checks")
    parser.add_argument("--previous", action="store_true", help="score the original training-label variant")
    args = parser.parse_args()
    cache = base.ROOT / "local" / ("matched" if args.previous else "matched17") / SPLIT
    tag = "previous_score" if args.previous else "transfer_score"
    rows, plan, held, mask, lookup = inputs()
    checks = preflight(cache, plan, mask)
    if args.score:
        score(cache, tag, rows, plan, held, mask, lookup, checks)


if __name__ == "__main__":
    main()
