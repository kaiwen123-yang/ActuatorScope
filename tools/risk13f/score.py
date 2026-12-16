"""P13QF. Replay a locked choice/risk comparison from simulation-only summaries."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, json_read, require, write
from .prepare import POP, collect
from .policy import BOUND, EPS, MENUS, RANK, RULES, policies, threshold


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT/"results"
PREFIX = "p13_joint_"
STATS = PREFIX+"stats.npz"
RECEIPT = PREFIX+"receipt.json"
NA = "NA"


def export(work, out):
    out.mkdir(parents=True, exist_ok=True)
    pieces = {}
    payload = {}
    for split in POP:
        pieces[split] = json_read(work/"decision"/split/"complete.done")
        for menu, row in collect(work, split).items():
            for field, v in row.items():
                payload[f"{split}_{menu}_{field}"] = v.astype("u1") if field in ("g","new","unique") else v
    require(all(v.dtype.kind in "uf" and np.isfinite(v).all() for v in payload.values()), "numeric fields")
    np.savez_compressed(out/STATS, **payload)
    info = dict(protocol=json_read(work/"protocol.lock"), protocol_sha=digest(work/"protocol.lock"),
                calibration=json_read(work/"calibration.lock"), calibration_sha=digest(work/"calibration.lock"),
                materialized=json_read(work/"C"/"set.done"), decisions=pieces, stats=digest(out/STATS))
    write(out/RECEIPT, info)


def json_hash(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(info, d):
    cal, source = info["calibration"], info["protocol"]
    require(info["calibration_sha"] == json_hash(cal) and info["protocol_sha"] == json_hash(source)
            and cal["protocol"] == info["protocol_sha"], "lock digest")
    require(source["cut"] == source["V"]["config"]["cut"] == 200 and
            source["C"]["signature"][2:4] == [640, 768], "wrong segment")
    require(info["materialized"]["exit"] == 0 and len(info["materialized"]["blocks"]) == 16,
            "calibration count")
    require(cal["cal"] == json_hash(info["decisions"]["C"]), "score lock")
    require(cal["thresholds"] == threshold(d["C"]), "calibration drift")
    for split, data in d.items():
        tag = info["decisions"][split]
        key = info["protocol_sha"] if split == "C" else info["calibration_sha"]
        n = POP[split][1]-POP[split][0]
        require(tag["input"] == key and tag["exit"] == 0 and len(tag["blocks"]) == n//8 and
                all(b["input"] == key and b["exit"] == 0 and b["number"] == i
                    for i,b in enumerate(tag["blocks"])), "bad signature "+split)
        for m, p in data.items():
            require(all(len(v) == n*8 and np.isfinite(v).all() for v in p.values()), "population")
            require(np.isin(p["g"], MENUS[m]).all() and np.isin(p["new"], MENUS[m]).all(), "action IDs")
            require(np.all(p["chosen"] <= p["joint"]+1e-12), "selected vs all")
            require(np.all(p["gn"]+EPS >= p["oracle"]) and np.all(p["signed"]+EPS >= p["oracle"]),
                    "oracle lower bound")
            np.testing.assert_allclose(p["chosen"], np.maximum(0., (p["d"]-p["gn"]+p["signed"])/p["scale"]),
                                       atol=1.e-10, rtol=1.e-9)
            np.testing.assert_allclose(p["harm"], np.where(p["signed"]-p["gn"] > EPS,
                                                           np.maximum(0., p["d"]/p["scale"]), 0.))
        require((data["D"]["oracle"]+EPS >= data["F"]["oracle"]).all() and
                np.all(data["F"]["fixed"]+1e-12 >= data["D"]["fixed"]), "nested menu")


def read(out):
    info = json_read(out/RECEIPT)
    require(info["stats"] == digest(out/STATS), "changed decision summary")
    with np.load(out/STATS, allow_pickle=False) as z:
        data = {s:{m:{f[4:]:z[f] for f in z.files if f.startswith(s+"_"+m+"_")} for m in MENUS}
                for s in POP}
    validate(info, data)
    return data, info["calibration"]["thresholds"]


def parent_max(x):
    return x.reshape(-1, 8).max(1)


def conditional(x, mask):
    return x[mask].mean() if mask.any() else NA


def group(x):
    return x.reshape(-1, 8).mean(1)


def tail(x):
    size = int(np.ceil(len(x)*.01))
    return np.sort(x)[-size:].mean()


def pairwise(change, draws):
    d = group(change)
    lo, hi = np.quantile(d[draws].mean(1), [.025, .975])
    loo = (d.sum()-d)/(len(d)-1)
    return dict(change_mrad=d.mean(), lo=lo, hi=hi, better_parents=int((d < -EPS).sum()),
                worse_parents=int((d > EPS).sum()), tied_parents=int((np.abs(d)<=EPS).sum()),
                drop_min_mrad=loo.min(), drop_max_mrad=loo.max())


def population(p, q, rule, menu, cal, action, upper, mask):
    x = {k:v[mask] for k,v in p[menu].items()}
    a = action[mask]
    n = len(a)//8
    full_best = p["F"]["oracle"][mask]
    dispute = x["g"] != x["new"]
    switch = a != x["g"]
    denied = dispute & ~switch
    actual = np.where(switch, x["signed"], x["gn"])
    regret = actual-x["oracle"]
    full = actual-full_best
    high = regret > BOUND
    loss = x["signed"]-x["gn"]
    harm = switch & (loss > EPS)
    help_ = switch & (loss < -EPS)
    joint_bad = parent_max(harm)
    calibrated = cal in MENUS
    if calibrated:
        cut = q[cal][rule]
        covered = parent_max(x[rule]) <= cut
        risk = upper[mask]
        if rule == "absolute":
            require(not np.any(parent_max(switch & high) & covered), "within-menu regret violation")
        else:
            require(not np.any(covered & joint_bad), "switched harm on covered parent")
            if rule == "harm":
                np.testing.assert_array_equal(covered, ~joint_bad)
    require(np.all((a == x["g"]) | (a == x["new"])), "unregistered alternative")
    return dict(histories=len(a), parents=n, disagreed=int(dispute.sum()), switched=int(switch.sum()),
                first_switched=int((a//7 != x["g"]//7).sum()),
                changed_second_only=int((switch & (a//7 == x["g"]//7)).sum()),
                switched_parents=int(parent_max(switch).sum()), kept_GN=int((~switch).sum()),
                rejected=int(denied.sum()), agreed=int((~dispute).sum()),
                hurt=int(harm.sum()), improved=int(help_.sum()), hurt_parents=int(joint_bad.sum()),
                conditional_harm=conditional(harm, switch), conditional_delta_mrad=conditional(loss, switch),
                conditional_regret_mrad=conditional(regret, switch),
                switched_over5=int((switch & high).sum()), rejected_over5=int((denied & high).sum()),
                agreed_over5=int((~dispute & high).sum()), all_over5=int(high.sum()),
                tracking_mrad=actual.mean(), menu_regret_mrad=regret.mean(), full_regret_mrad=full.mean(),
                menu_oracle_mrad=x["oracle"].mean(), full_oracle_mrad=full_best.mean(),
                q95_full_mrad=np.quantile(full, .95), max_full_mrad=full.max(),
                tail_n=int(np.ceil(.01*len(full))), tail_full_mrad=tail(full),
                bound_disputed_mrad=conditional(risk, dispute) if calibrated and rule != "harm" else NA,
                threshold=cut if calibrated else NA,
                covered=int(covered.sum()) if calibrated else NA,
                coverage=covered.mean() if calibrated else NA), actual


def comparison(split, p, q):
    first, end = POP[split]
    n = end-first
    draws = np.random.default_rng(111217).integers(n, size=(10000, n))
    result = dict(summary=[], contrasts=[], expansion=[], parents=[], switches=[])
    actions, costs = {}, {}
    mask = np.repeat(np.arange(n)%4+1, 8)
    for menu, rule, src, selected, upper in policies(p, q):
        label = f"{menu}_{rule}_{src}"
        same_menu = src in (NA, menu)
        if same_menu:
            actions[menu, rule] = selected
        rows = []
        for task in range(5):
            subset = mask == task if task else mask > 0
            stats, y = population(p, q, rule, menu, src, selected, upper, subset)
            result["summary"].append(dict(split=split, menu=menu, rule=rule, calibrated_for=src,
                                          task=task, **stats))
            if task == 0:
                costs[label] = y
        x = p[menu]
        if same_menu and rule in RULES:
            for i in np.flatnonzero(selected != x["g"]):
                result["switches"].append(dict(split=split, menu=menu, rule=rule,
                    parent=first+i//8, history=i%8, GN4=x["g"][i], signed=x["new"][i],
                    predicted_gain_mrad=x["d"][i], actual_gain_mrad=x["gn"][i]-x["signed"][i],
                    realized_regret_mrad=x["signed"][i]-x["oracle"][i]))
    for label, value in costs.items():
        menu = label[0]
        for ref in dict.fromkeys((f"{menu}_GN4_NA", f"{menu}_signed_NA", "F_GN4_NA", "F_signed_NA")):
            reference = costs[ref]
            oracle = p["F"]["oracle"]
            result["contrasts"].append(dict(split=split, policy=label, baseline=ref, parents=n,
                **pairwise(value-reference, draws),
                tail_change_mrad=tail(value-oracle)-tail(reference-oracle)))
    for rule in ("GN4", "signed", *RULES):
        def key(m):
            return f"{m}_{rule}_{m if rule in RULES else NA}"
        for task in range(5):
            subset = mask == task if task else mask > 0
            small, large = [costs[key(m)][subset] for m in ("D", "F")]
            da, fa = [actions[m, rule][subset] for m in ("D", "F")]
            d, f = [p[m]["oracle"][subset] for m in ("D", "F")]
            increase = (large-f)-(small-d)
            change = large-small
            np.testing.assert_allclose(increase-(d-f), change, atol=1.e-10)
            count = len(d)//8
            sample = draws if not task else np.random.default_rng(111217).integers(count, size=(10000, count))
            delta = pairwise(increase, sample)
            result["expansion"].append(dict(split=split, rule=rule, task=task, parents=count,
                histories=len(d), distinct_D=p["D"]["unique"][subset].mean(),
                distinct_F=p["F"]["unique"][subset].mean(), oracle_gain_mrad=(d-f).mean(),
                has_gain=int((d-f > EPS).sum()), off_diagonal=int((fa//7 != fa%7).sum()),
                changed_first=int((fa//7 != da//7).sum()), improved=int((change < -EPS).sum()),
                worsened=int((change > EPS).sum()), regret_increase_mrad=delta["change_mrad"],
                regret_lo=delta["lo"], regret_hi=delta["hi"], **pairwise(change, sample)))
    g = {k:group(v) for k,v in costs.items()}
    for i in range(n):
        result["parents"].append(dict(split=split, parent=first+i, task=1+i%4,
             oracle_D_mrad=group(p["D"]["oracle"])[i], oracle_F_mrad=group(p["F"]["oracle"])[i],
             **{k:v[i] for k,v in g.items()}))
    return result


def calculate(out):
    d, q = read(out)
    tables = dict(coverage=[])
    for split, p in d.items():
        for rule in (*RULES, "fixed"):
            for menu, src in (("D","D"), ("F","F"), ("F","D")):
                score = parent_max(p[menu][rule])
                covered = score <= q[src][rule]
                tables["coverage"].append(dict(split=split, rule=rule, menu=menu, calibrated_for=src,
                     calibration_parents=128, rank=RANK, threshold=q[src][rule], parents=len(score),
                     covered=int(covered.sum()), coverage=covered.mean(),
                     median=float(np.median(score)), q95=float(np.quantile(score, .95)), maximum=score.max()))
        if split != "C":
            for k,v in comparison(split, p, q).items():
                tables.setdefault(k, []).extend(v)
    return tables


def run(work, out):
    if work:
        require(out != TABLES, "use a separate output directory")
        export(work, out)
    for name, rows in calculate(out).items():
        path = out/(PREFIX+name+".csv")
        if work:
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                for row in rows:
                    writer.writerow({k:f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                                     for k,v in row.items()})
        with path.open(encoding="utf-8", newline="") as stream:
            for i, (row, ref) in enumerate(zip(rows, csv.DictReader(stream), strict=True)):
                for k,v in row.items():
                    if isinstance(v, (float, np.floating)):
                        require(abs(float(ref[k])-v) < 1e-8*(1+abs(v)), f"{name} row {i} {k}")
                    else:
                        require(str(v) == ref[k], f"{name} row {i} {k}")
        print("PASS", name, len(rows))
    if work:
        write(out/"score.done", dict(exit=0, source=digest(Path(__file__)),
                                      outputs={p.name:digest(p) for p in out.glob(PREFIX+"*")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, default=TABLES)
    args = p.parse_args()
    run(args.work, args.out)
