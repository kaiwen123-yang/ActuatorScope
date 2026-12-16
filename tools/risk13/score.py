"""P13Q public numerical audit and paired decision evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, json_read, pick, require, write
from .evidence import ROOT, SPLITS, load_visible
from .model import CONFIG, VARIANTS, check_lock, forecast, quantiles
from .policy import masks, policies, verify_policy

TABLES = ROOT/"results"
PREFIX = "p13_risk_"
STATS = PREFIX+"stats.npz"
RECEIPT = PREFIX+"receipt.json"
STAGES = ("calibration", "validation", "Q", "R")
BASELINES = ("G0", "cost8", "P12harm", "GN4", "full_point", "full_upper")
DIAGNOSTICS = (*BASELINES, "D9", "cap060", "full_point_gate_GN4", "full_upper_gate_cap060")
NA = "NA"


def export(work, out):
    policy_digest = check_lock(work)
    payload = {}
    locks = {}
    for split in STAGES:
        p = forecast(work, split)
        tag = json_read(work/split/"prediction.done")
        source = work/split/"set.done"
        require(tag["config"]["source"] == digest(source), "changed generation")
        if split == "R":
            require(tag["config"]["policy"] == policy_digest, "unlocked R")
        else:
            require(digest(work/split/"prediction.done") == json_read(work/"policy.lock")["forecasts"][split],
                    "old evidence drift")
        j = load_visible(work, split, labels=True)["J"]
        for name, a in {**p, "J":j}.items():
            value = a.astype("u1") if a.dtype.kind in "iu" else a
            payload[split+"_"+name] = value
        locks[split] = dict(prediction=tag, generated=json_read(source))
    require(all(v.dtype.kind in "uf" and np.isfinite(v).all() for v in payload.values()), "numeric only")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/STATS, **payload)
    receipt = dict(sets=locks, model=json_read(work/"model.lock"), policy=json_read(work/"policy.lock"),
                   inputs=json_read(work/"input.lock"), policy_sha=policy_digest, stats_sha=digest(out/STATS))
    write(out/RECEIPT, receipt)


def hash_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load(out):
    r = json_read(out/RECEIPT)
    require(hash_json(r["model"]) == r["policy"]["model"] and hash_json(r["inputs"]) == r["model"]["input"],
            "invalid model binding")
    require(r["stats_sha"] == digest(out/STATS) and r["policy_sha"] == hash_json(r["policy"]), "lock drift")
    with np.load(out/STATS, allow_pickle=False) as z:
        for split in STAGES:
            receipt = r["sets"][split]
            tag, generation = receipt["prediction"], receipt["generated"]
            require(tag["config"]["model"] == hash_json(r["model"]) and
                    tag["config"]["source"] == hash_json(generation) and
                    generation["input"] == hash_json(r["inputs"]), "unbound split")
            lo, hi = SPLITS[split]
            require(len(generation["blocks"]) == (hi-lo)//8, "partial split")
            if split == "R":
                require(tag["config"]["policy"] == r["policy_sha"] and all(
                    m["config"]["policy"] == r["policy_sha"] for m in generation["blocks"]), "invalid R")
            else:
                require(hash_json(tag) == r["policy"]["forecasts"][split], "incorrect old forecast")
            data = {f[len(split)+1:]:z[f] for f in z.files if f.startswith(split+"_")}
            y = data.pop("J")
            require(y.shape == ((hi-lo)*8, 7), "wrong population")
            verify_policy(data, y, r["policy"]["q"])
            if split == "calibration":
                require(quantiles(data, y) == r["policy"]["q"], "wrong thresholds")
            yield split, data, y, r["policy"]["q"]


def previous(split, p, j):
    with np.load(TABLES/"p12_risk_decisions.npz", allow_pickle=False) as old:
        np.testing.assert_array_equal(old[split+"_cost"], j)
        np.testing.assert_array_equal(old[split+"_G0"], p["G0"])
        np.testing.assert_array_equal(old[split+"_cost8"][:, 0], p["cost8"])
        cutoff = json_read(TABLES/"p12_risk_receipt.json")["policy"]["thresholds"]["cost8"]["harm"]
        a, d, s = old[split+"_cost8"].T
        take = np.where(d/s > cutoff, a, p["G0"])
        np.testing.assert_array_equal(take, p["P12harm"])


def tail(values):
    k = int(np.ceil(len(values)*.01))
    return k, np.sort(values)[-k:].mean()


def paired(err, ref, draws):
    d = (err-ref).reshape(-1, 8).mean(1)
    interval = np.quantile(d[draws].mean(1), [.025, .975])
    loo = (d.sum()-d)/(len(d)-1)
    eps = CONFIG["common_tolerance"]
    return dict(change_mrad=d.mean(), lo=interval[0], hi=interval[1],
                improved=int((d < -eps).sum()), tied=int((np.abs(d) <= eps).sum()),
                harmed=int((d > eps).sum()), drop_min_mrad=loo.min(), drop_max_mrad=loo.max())


def evaluate(split, p, actual, q):
    """All policies operate on visible predictions first. Apply the labels only for metrics."""
    actions = list(policies(p, q))
    n = len(actual)//8
    idx = np.repeat(np.arange(n), 8)
    first = SPLITS[split][0]
    regret = actual-actual.min(1, keepdims=True)
    per = {name:pick(regret, a) for name, a, *_ in actions}
    draws = np.random.default_rng(CONFIG["boot_seed"]).integers(0, n, size=(10000, n))
    strata = masks(p, actual)
    results = dict(summary=[], pairs=[], strata=[], parents=[], cases=[])
    tol = CONFIG["common_tolerance"]
    margin = CONFIG["margin"]
    best = actual.min(1)
    for parent in range(n):
        sl = slice(8*parent, 8*parent+8)
        results["parents"].append(dict(split=split, parent=first+parent, task=1+parent%4,
            oracle_mrad=best[sl].mean(), **{k:v[sl].mean() for k, v in per.items()}))
    for name, a, prop, accepted, upper in actions:
        e = per[name]
        wrong = e > tol
        exceed = e > margin
        changed = a != p["GN4"]
        is_bound = upper is not None
        if is_bound:
            variant = next(v for v in VARIANTS if name.startswith(v+"_"))
            margin_values = upper - p[variant+"_point"]
        joint = ((regret <= upper+1.e-12).reshape(n, 56).all(1) if is_bound else None)
        if accepted is not None:
            require(not np.any(accepted & exceed & joint[idx]), "certificate violated on covered parent")
        for task in range(5):
            keep = (idx%4+1 == task) if task else idx >= 0
            count, worst = tail(e[keep])
            just = keep[::8]
            k = int(just.sum())
            approved = keep & accepted if accepted is not None else None
            eligible = accepted is not None
            results["summary"].append(dict(
                split=split, method=name, task=task, parents=k, histories=int(keep.sum()),
                tracking_mrad=(best[keep]+e[keep]).mean(), regret_mrad=e[keep].mean(),
                q95_mrad=np.quantile(e[keep], .95), worst_mrad=e[keep].max(),
                tail1_n=count, tail1_mrad=worst, wrong=int(wrong[keep].sum()),
                over5=int(exceed[keep].sum()), over5_parents=int(exceed[keep].reshape(k, 8).any(1).sum()),
                disagreement_GN4=int(changed[keep].sum()), worse_GN4=int((e[keep] > per["GN4"][keep]+tol).sum()),
                covered_parents=int(joint[just].sum()) if is_bound else NA,
                coverage=joint[just].mean() if is_bound else NA,
                mean_upper_mrad=pick(upper, a)[keep].mean() if is_bound else NA,
                mean_margin_mrad=margin_values[keep].mean() if is_bound else NA,
                accepted=int(approved.sum()) if eligible else NA,
                accepted_parents=int(approved.reshape(n, 8).any(1).sum()) if eligible else NA,
                accepted_over5=int((approved & exceed).sum()) if eligible else NA,
                accepted_over5_parents=int((approved & exceed).reshape(n, 8).any(1).sum()) if eligible else NA,
                conditional_mrad=e[approved].mean() if eligible and approved.any() else NA,
                rejected=int((keep & ~accepted).sum()) if eligible else NA,
                switched_back=int((keep & (a != prop)).sum()) if eligible else NA,
                fallback_over5=int((keep & ~accepted & exceed).sum()) if eligible else NA))
        for ref in BASELINES:
            results["pairs"].append(dict(split=split, method=name, reference=ref, parents=n,
                **paired(e, per[ref], draws), tail_diff_mrad=tail(e)[1]-tail(per[ref])[1]))
        if name in DIAGNOSTICS:
            for label, subset in strata.items():
                size = int(subset.sum())
                results["strata"].append(dict(split=split, method=name, stratum=label, histories=size,
                    parents=int(subset.reshape(n, 8).any(1).sum()), population=len(e),
                    wrong=int(wrong[subset].sum()), over5=int(exceed[subset].sum()),
                    regret_mrad=e[subset].mean() if size else NA, worst_mrad=e[subset].max() if size else NA,
                    changed_G0=int((a[subset] != p["G0"][subset]).sum()),
                    improvement_G0_mrad=(per["G0"]-e)[subset].mean() if size else NA))
    # Fixed diagnostic: prior Q/80/1 plus the largest G0 and primary errors per fold.
    for i in sorted({int(per[k].argmax()) for k in ("G0", "full_point", "GN4")} |
                    ({80*8+1} if split == "Q" else set())):
        for j in range(7):
            results["cases"].append(dict(split=split, parent=i//8+first, history=i%8, action=j,
                gain=p["gain"][i, j], true_mrad=actual[i, j], regret_mrad=regret[i, j],
                votes8=int((p["world_choice"][i, :8]==j).sum()),
                votes4=int((p["world_choice"][i, 8:12]==j).sum()),
                votes9=int((p["world_choice"][i, 12:]==j).sum()),
                predicted_mrad=p["full_point"][i, j],
                upper_mrad=p["full_point"][i, j]+q["full"]*p["full_scale"][i, j],
                **{k:int(p[k][i]) for k in ("G0", "cost8", "GN4", "D9")}))
    return results


def save_or_check(path, rows, generate):
    if generate:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k:f"{v:.11g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
    with path.open(encoding="utf-8", newline="") as f:
        for r, ref in zip(rows, csv.DictReader(f), strict=True):
            require(set(r) == set(ref), "wrong table fields")
            for k, v in r.items():
                if isinstance(v, (float, np.floating)):
                    require(abs(float(ref[k])-v) < 1.e-8*(1+abs(v)), f"numeric mismatch {path.name} {k}")
                else:
                    require(str(v) == ref[k], f"field mismatch {path.name} {k}")
    print("PASS", path.name, len(rows), flush=True)


def run(out, work):
    if work:
        require(out != TABLES, "use a separate generation directory")
        export(work, out)
    tables = {}
    for split, data, truth, q in load(out):
        if split != "R":
            previous(split, data, truth)
        if split == "calibration":
            continue
        for k, v in evaluate(split, data, truth, q).items():
            tables.setdefault(k, []).extend(v)
    for k, rows in tables.items():
        save_or_check(out/(PREFIX+k+".csv"), rows, work is not None)
    if work:
        write(out/"summary.done", dict(status="done", exit=0, source=digest(Path(__file__)),
                                        outputs={p.name:digest(p) for p in out.glob(PREFIX+"*")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--out", type=Path, default=TABLES)
    args = parser.parse_args()
    run(args.out, args.work)
