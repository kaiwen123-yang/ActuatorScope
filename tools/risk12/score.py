"""AS-P12Q. Entire-parent coverage, selective switching and fallback-inclusive loss."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .core import (CONFIG, PROPOSALS, RULES, TOL, accept, conformal_scores, digest,
                   json_read, pick, require, write)
from .lock import locked, truth


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT/"results"
PREFIX = "p12_risk_"


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})
    os.replace(tmp, path)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def visible(work, source, split):
    if split != "Q":
        h = json_read(work/"protocol.json")["inputs"][split][0]
        require(h == digest(source/"family"/(split+".npz")), "changed responses")
        with np.load(work/f"{split}_visible.npz", allow_pickle=False) as z:
            return dict(z), truth(source, split)
    result = json_read(work/"Q.done")
    require(result["exit"] == 0 and result["protocol"] == digest(work/"Q.lock") and
            json_read(work/"Q.lock")["policy"] == digest(work/"policy.lock"), "Q not bound")
    require(len(result["blocks"]) == 32, "incomplete Q")
    preds, targets = [], []
    for j, row in enumerate(result["blocks"]):
        stem = work/"Q"/f"{j*8:03d}"
        rhs = stem.with_name(stem.name+"_cost.npy")
        require(row["Q"] == list(range(j*8, j*8+8)) and row["exit"] == 0 and
                row["protocol"] == result["protocol"] and row["forecast"] == digest(stem.with_suffix(".npz"))
                and row["truth"] == digest(rhs), "wrong Q section")
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
            preds.append(dict(z))
        targets.append(np.load(rhs, allow_pickle=False))
    return {k:np.concatenate([p[k] for p in preds]) for k in preds[0]}, np.concatenate(targets)


def bootstrap(diff, draws):
    return np.quantile(diff[draws].mean(1), [.025, .975])


def aggregate(v):
    return v.reshape(-1, 8).mean(1)


def metrics(split, task, proposal, rule, fb, cost, candidate, selected, status, width,
            thresholds, reference, draws):
    proposed, estimate, _ = candidate.T
    proposed = proposed.astype(int)
    changed = proposed != fb
    action = np.where(selected, proposed, fb)
    tracked, raw, gray = pick(cost, action), pick(cost, proposed), pick(cost, fb)
    best = cost.min(1)
    err, gain = tracked-best, gray-raw
    parents = len(cost)//8
    require(not np.any(selected & ~changed), "false switch")
    bad = selected & (gain < -TOL)
    good = selected & (gain > TOL)
    same = selected & (np.abs(gain) <= TOL)
    joint_bad = bad.reshape(-1, 8).any(1)
    joint_acc = selected.reshape(-1, 8).any(1)
    if status is not None:
        require(not np.any(status & joint_bad), "harm on a covered parent")
        if rule == "harm":
            require(np.array_equal(status, ~joint_bad), "incorrect binary event coverage")
    lo, hi = bootstrap(aggregate(tracked-gray), draws)
    rlo, rhi = bootstrap(aggregate(tracked-raw), draws)
    clo, chi = bootstrap(aggregate(tracked-reference), draws)
    def cond(arr):
        return float(arr[selected].mean()) if selected.any() else "NA"
    row = dict(split=split, task=task, proposal=proposal, rule=rule, parents=parents, histories=len(cost),
               covered_parents=int(status.sum()) if status is not None else "NA",
               coverage=status.mean() if status is not None else "NA",
               threshold=thresholds.get(rule, "NA"), margin_mrad=width[changed].mean()
               if width is not None and changed.any() else "NA", disputed=int(changed.sum()),
               agreed=int((~changed).sum()), accepted=int(selected.sum()),
               accepted_parents=int(joint_acc.sum()), retained_G0=int((~selected).sum()),
               switched_back=int((changed & ~selected).sum()), improved=int(good.sum()), hurt=int(bad.sum()),
               hurt_parents=int(joint_bad.sum()), tied=int(same.sum()), harm_rate=cond(bad),
               conditional_gain_mrad=cond(gain), conditional_regret_mrad=cond(err),
               accepted_wrong=int((selected & (err > TOL)).sum()) if selected.any() else "NA",
               tracking_mrad=tracked.mean(), regret_mrad=err.mean(), q95_mrad=np.quantile(err, .95),
               worst_mrad=err.max(), vs_G0_mrad=(tracked-gray).mean(), G0_lo=lo, G0_hi=hi,
               vs_raw_mrad=(tracked-raw).mean(), raw_lo=rlo, raw_hi=rhi,
               vs_cost8_mrad=(tracked-reference).mean(), cost8_lo=clo, cost8_hi=chi)
    logs = dict(tracking_mrad=aggregate(tracked), regret_mrad=aggregate(err),
                disputed=changed.reshape(-1, 8).sum(1), accepted=selected.reshape(-1, 8).sum(1),
                helped=good.reshape(-1, 8).sum(1), hurt=bad.reshape(-1, 8).sum(1),
                covered=status.astype(int) if status is not None else ["NA"]*parents)
    return row, logs


def score_one(name, z, cost, policy):
    require(np.isfinite(cost).all() and cost.shape == (1024 if name == "validation" else 2048, 7),
            "wrong parent set")
    n = len(cost)//8
    mask = np.repeat(np.arange(n)%4+1, 8)
    idx = np.arange(n) + (512 if name == "validation" else 0)
    fb = z["fb"]
    raw8 = pick(cost, z["cost8"][:, 0].astype(int))
    key = np.random.default_rng(CONFIG["boot_seed"])
    draws = {t:key.integers(0, size, (10000, size)) for t, size in
             [(0, n), (1, n//4), (2, n//4), (3, n//4), (4, n//4)]}
    details, parents, hard = [], [], []
    for p in ("G0", *PROPOSALS):
        if p == "G0":
            candidate = np.column_stack((fb, np.zeros(len(fb)), np.ones(len(fb))))
            thresholds = {}
        else:
            candidate = z[p]
            thresholds = policy["thresholds"][p]
        scores = conformal_scores(candidate, fb, cost)
        for rule in (("raw",) if p == "G0" else RULES):
            accepted = accept(rule, candidate, fb, z["V"], policy["high"],
                              thresholds or dict(absolute=0., lower=0., harm=0.))
            for task in range(5):
                sub = mask == task if task else mask > 0
                status = scores[rule][sub[::8]] <= thresholds[rule] if rule in scores else None
                margin = None
                if rule == "absolute":
                    margin = np.full(int(sub.sum()), thresholds[rule])
                if rule == "lower":
                    margin = thresholds[rule]*candidate[sub, 2]
                row, logs = metrics(name, task, p, rule, fb[sub], cost[sub], candidate[sub],
                                    accepted[sub], status, margin, thresholds, raw8[sub], draws[task])
                details.append(row)
                if not task:
                    for i in range(n):
                        parents.append(dict(split=name, proposal=p, rule=rule, parent=idx[i], task=1+i%4,
                                            **{k:v[i] for k, v in logs.items()}))
            if p in ("pair", "cost8", "fork_mean") and rule in ("harm", "lower", "absolute"):
                proposal = candidate[:, 0].astype(int)
                gain = pick(cost, fb)-pick(cost, proposal)
                for j in np.flatnonzero(accepted):
                    hard.append(dict(split=name, proposal=p, rule=rule, parent=idx[j//8],
                                     history=j%8, G0=fb[j], chosen=proposal[j], predicted_gain=candidate[j, 1],
                                     scale=candidate[j, 2], V=z["V"][j], gain_mrad=gain[j],
                                     regret_mrad=cost[j, proposal[j]]-cost[j].min()))
    return details, parents, hard


def verify(path, both=True):
    rows = read(path/(PREFIX+"summary.csv"))
    logs = read(path/(PREFIX+"parents.csv"))
    cal = read(path/(PREFIX+"thresholds.csv"))
    require(len(cal) == 21 and all(r["rank"] == "117" for r in cal), "calibration table")
    by = {}
    for r in logs:
        by.setdefault((r["split"], r["proposal"], r["rule"]), []).append(r)
    require(len(by) == (100 if both else 50) and len(rows) == 5*len(by), "policy count")
    for r in rows:
        split, name, rule = r["split"], r["proposal"], r["rule"]
        group = by[split, name, rule]
        group = [a for a in group if r["task"] == "0" or a["task"] == r["task"]]
        require(len(group) == len({a["parent"] for a in group}) == int(r["parents"]), "parent count")
        for k in ("disputed", "accepted", "hurt"):
            require(int(r[k]) == sum(int(a[k]) for a in group), k)
        for k in ("tracking_mrad", "regret_mrad"):
            np.testing.assert_allclose(np.mean([float(a[k]) for a in group]), float(r[k]), atol=1e-9)
        require(int(r["accepted"])+int(r["switched_back"]) == int(r["disputed"]), "fallback counts")
        require(int(r["accepted"])+int(r["retained_G0"]) == int(r["histories"]), "all histories")
        require(int(r["accepted"]) == sum(int(r[k]) for k in ("hurt", "tied", "improved")), "switch counts")
        require((r["harm_rate"] == "NA") == (int(r["accepted"]) == 0), "conditional denominator")
        if r["coverage"] != "NA":
            require(sum(int(a["covered"]) for a in group) == int(r["covered_parents"]), "coverage")
            require(not any(int(a["covered"]) and int(a["hurt"]) for a in group), "harm on covered parent")
        if rule == "harm":
            require(int(r["parents"]) == int(r["covered_parents"])+int(r["hurt_parents"]), "harm event")
    print("PASS", len(rows), "rows", len(logs), "parent rows", len(cal), "thresholds")


def main(args):
    if not args.work:
        verify(args.out or TABLES)
        return
    policy = locked(args.work)
    cal, costs = visible(args.work, args.source, "calibration")
    thresholds = []
    for p in PROPOSALS:
        scores = conformal_scores(cal[p], cal["fb"], costs)
        for rule, t in policy["thresholds"][p].items():
            require(t == np.sort(scores[rule])[116], "wrong cutoff")
            thresholds.append(dict(proposal=p, rule=rule, rank=117, n_calibration=128,
                                   threshold=t, calibration_covered=int((scores[rule] <= t).sum()),
                                   training_V75_mrad=policy["high"], policy_sha=digest(args.work/"policy.lock")))
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    all_rows, all_parents, acceptances = [], [], []
    for name in (("validation",) if args.old_only else ("validation", "Q")):
        z, truth_cost = visible(args.work, args.source, name)
        rows, parents, cases = score_one(name, z, truth_cost, policy)
        all_rows.extend(rows)
        all_parents.extend(parents)
        acceptances.extend(cases)
        for r in rows:
            if r["task"] == 0 and r["proposal"] in ("G0", "pair", "cost8", "fork_mean"):
                print(name, r["proposal"], r["rule"], "accepted", r["accepted"],
                      "hurt", r["hurt"], "regret", round(r["regret_mrad"], 6), flush=True)
    for key, rows in (("summary", all_rows), ("parents", all_parents),
                      ("thresholds", thresholds), ("switches", acceptances)):
        save(out/(PREFIX+key+".csv"), rows)
    verify(out, not args.old_only)
    write(out/"score.done", dict(source=digest(Path(__file__)), policy=digest(args.work/"policy.lock"),
                                 exit=0, files={p.name:digest(p) for p in out.glob(PREFIX+"*.csv")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--old-only", action="store_true")
    args = cli.parse_args()
    if args.work and not (args.source and args.out):
        cli.error("score requires --source and --out")
    main(args)
