"""AS-P12H gate scores and lower bounds. Simulation development parents only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from p12_alt import BLOCK, CASES, ROOT, WORK, check, code_hash, plant
from p11_dag import locked, record


def save(name, rows):
    path = ROOT/"results"/f"p12_alt_{name}.csv"
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".pending")
    with temp.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: "NA" if v is None else format(v, ".10g")
                          if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    temp.replace(path)
    return plant.digest(path)


def source(name, size):
    document = json.loads((WORK/f"completed_{size}.json").read_text())
    check(document["exit"] == 0 and document["signature"] == code_hash(), "code or job mismatch")
    parts = document["cases"][name]
    check(len(parts) == size//BLOCK and document["hardware"] is False, "invalid partition")
    chunks = []
    for i, part in enumerate(parts):
        file = WORK/name/f"block_{i*BLOCK:03}.npz"
        check(json.loads(file.with_suffix(".done").read_text()) == part and part["exit"] == 0
              and part["signature"] == document["signature"] and part["case"] == name
              and part["begin"] == i*BLOCK and part["sha256"] == plant.digest(file), "cache mismatch")
        with np.load(file, allow_pickle=False) as d:
            chunks.append({k: d[k] for k in d.files})
    data = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    check(np.array_equal(data["parent"], np.repeat(np.arange(size), 8)), "parent count")
    return data


def summary(data):
    pair = lambda a: a.reshape(-1, 2, *a.shape[1:])
    y, rx, menu, gain = (pair(data[k]) for k in ("labels", "rx", "plan", "gain"))
    cut, parameters, goals = (pair(data[k]) for k in ("cut", "params", "ref"))
    check(np.array_equal(parameters[:, 0], parameters[:, 1]) and np.array_equal(goals[:, 0], goals[:, 1]),
          "different devices or goals inside pair")
    cost = lambda traj: plant.rms(traj-goals[:, :, None])
    J = cost(y)
    oracle = J.min(2)
    forced = J.mean(1).min(1)-oracle.mean(1)
    check(np.all(forced >= -1e-9), "invalid lower bound")
    action = y[:, :, 1:]-y[:, :, :1]
    half = .5*plant.rms(action[:, 0]-action[:, 1]).mean(-1)
    def regret(which):
        chosen = cost(pair(data[which])).argmin(2)
        return (np.take_along_axis(J, chosen[..., None], axis=2)[..., 0]-oracle).mean(1)
    menu_equal = (menu[:, 0] == menu[:, 1]).all((1, 2)) & (gain[:, 0] == gain[:, 1]).all(1)
    check(menu_equal.all(), "menu mismatch")
    observed = np.abs(rx[:, 0, -10:]-rx[:, 1, -10:])
    early = (rx[:, 0, :-10] != rx[:, 1, :-10]).any((1, 2))
    check(early.all() and np.all(observed[..., 0] == 0), "history timing")
    unit = rx[:, 0, -1, 6]
    threshold = np.zeros((len(y), 1, 8))
    threshold[:, 0, 1] = 2*unit
    threshold[:, 0, 2] = 4000*unit
    threshold[:, 0, 5] = 200*unit
    z_gap = np.abs(cut[:, 0, 5]-cut[:, 1, 5])
    same_other = (cut[:, 0] == cut[:, 1])[:, np.arange(19) != 5].all(1)
    exact = same_other & (z_gap == 0)
    np.testing.assert_array_equal(y[exact, 0], y[exact, 1])
    # PD, PID and cascade are paired within devices, never treated as independent parents.
    modes = parameters[:, 0, 8].astype(int)
    law = np.array(["PD", "PID", "cascade"])[modes]
    anti = np.array(["backcalc", "conditional", "clamp", "free"])[parameters[:, 0, 9].astype(int)]
    anti[modes == 0] = "PD"
    du = menu[:, 0, 1:]-menu[:, 0, :1]
    singular = np.linalg.svd(du, compute_uv=False)
    return dict(pid=data["parent"][::2], J=J, G0=regret("G0"), G1=regret("G1"),
                forced=forced, half=half, same_other=same_other, z=z_gap, law=law, anti=anti,
                exact=(observed == 0).all((1, 2)), approx=(observed <= threshold+1e-12).all((1, 2)),
                max_angle_mrad=1000*observed[..., 1].max(1), max_current_A=observed[..., 5].max(1),
                aa=pair(data["aa"]), clip=pair(data["clip"]),
                rank=(singular > 1e-7*singular[:, :1]).sum(1),
                energy_rad2=(du**2).sum(-1).mean(1),
                tv_rad=np.abs(np.diff(du, axis=-1)).sum(-1).mean(1))


def ci(array):
    valid = array[np.isfinite(array)]
    return tuple(np.quantile(valid, [.025, .975])) if len(valid) else (None, None)


def rate(total, count):
    return total/count if count else None


def interval(total, count):
    return ci(np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0))


def winners(cost, threshold):
    if threshold is None:
        return np.eye(7, dtype=bool)[cost.argmin(-1)]
    return cost <= cost.min(-1, keepdims=True)+threshold


def disjoint(good):
    return ~(good[:, 0] & good[:, 1]).any(1)


def evaluate(case, s, task, law, old):
    population = s["pid"] % 4 == task-1
    tol = np.quantile(np.abs(s["aa"][population]), .95)
    mask = population & ((s["law"] == law) if law != "all" else True)
    select = lambda k: s[k][mask]
    ids = select("pid")
    unique, group = np.unique(ids, return_inverse=True)
    n = len(unique)
    m = len(ids)
    # Each law category always has the same number of paired runs within each parent.
    check(np.all(np.bincount(group) == m//n), "unbalanced parent groups")
    total = lambda values: np.bincount(group, weights=values, minlength=n)
    average = lambda values: total(values)*n/m
    J = select("J")
    fixed = J.mean((0, 1))
    choice = J.min(-1).mean(1)
    # Center before averaging. If one menu index wins in every row, this
    # expression is exactly zero and a normalized Gate A3 is undefined.
    centered = J-J.min(-1, keepdims=True)
    margin = centered.mean((0, 1)).min()
    aa = average(select("aa").mean(1))
    mdd = 2.8*aa.std(ddof=1)/np.sqrt(n)
    delta = select("G1")-select("G0")
    g = delta.mean()
    rep = np.random.default_rng(111217).integers(0, n, (10_000, n))
    weights = np.zeros((len(rep), n))
    np.add.at(weights, (np.arange(len(rep))[:, None], rep), 1.)
    candidate = np.stack([average(col) for col in centered.mean(1).T], axis=1)
    boot_h = (weights@candidate).min(1)/n
    boot_d = weights@average(delta)/n
    hlo, hhi = ci(boot_h)
    dlo, dhi = ci(boot_d)
    clip = select("clip")
    rows = []
    for label, threshold, paired in (("strict", None, select("exact")), ("tolerance", tol, select("approx"))):
        good = winners(J, threshold)
        share = (good/good.sum(-1, keepdims=True)).mean((0, 1))
        no_common = disjoint(good)
        ties = max(old, tol)
        safe = disjoint(winners(J, ties))
        count = int(paired.sum())
        hits = int((no_common & paired).sum())
        frac = rate(hits, count)
        pair_counts = total(paired)
        denom = weights@pair_counts
        nmatch = int(np.count_nonzero(pair_counts))
        mlo, mhi = ci(denom/m)
        # Conditional intervals are uninformative with fewer than two supported parents.
        def conditional(x):
            return interval(weights@total(x*paired), denom) if nmatch >= 2 else (None, None)
        alo, ahi = conditional(no_common)
        flo, fhi = conditional(select("forced"))
        slo, shi = conditional(select("half"))
        def among(x):
            return x[paired].mean() if count else None
        controls = [share.max() <= .5, margin >= 10*mdd if mdd > 0 else None,
                    g >= .2*margin if margin > 0 else None, frac >= .1 if count else None]
        status = ["NA" if b is None else "pass" if b else "fail" for b in controls]
        only_z = paired & select("same_other") & (select("z") > 1e-9)
        rows.append(dict(case=case, task=task, firmware=law, ties=label, parents=n, histories=m*2,
                         pairs=m, same_menu_pairs=m, matched_pairs=count, matched_parents=nmatch,
                         matched_frac=count/m, matched_low=mlo, matched_high=mhi, different=hits,
                         different_frac=frac, A4_low=alo, A4_high=ahi,
                         valid_ratio_draws=int((denom > 0).sum()), tie_mrad=threshold or 0.,
                         max_tie_old_new_mrad=ties, different_at_max_tie=int((paired & safe).sum()),
                         max_share=share.max(), **{f"opt_{j}": x for j, x in enumerate(share)},
                         best_fixed=fixed.argmin(), fixed_mrad=fixed.min(), oracle_mrad=choice.mean(),
                         H_mrad=margin, H_low=hlo, H_high=hhi, sd_AA_mrad=aa.std(ddof=1), MDD_mrad=mdd,
                         G0_mrad=select("G0").mean(), G1_mrad=select("G1").mean(), G1_minus_G0_mrad=g,
                         G_diff_low=dlo, G_diff_high=dhi, fraction_H=rate(g, margin) if margin > 0 else None,
                         no_clip=int((~clip.any(-1)).sum()), still_clip=int(clip[:, :, -1].sum()),
                         recovered=int((clip.any(-1) & ~clip[:, :, -1]).sum()),
                         mean_rank=select("rank").mean(), mean_energy_rad2=select("energy_rad2").mean(),
                         mean_tv_rad=select("tv_rad").mean(), isolated_integral_pairs=only_z.sum(),
                         different_isolated=(only_z & no_common).sum(), mean_integral_gap_Nm=among(select("z")),
                         mean_forced_regret_mrad=among(select("forced")), forced_low=flo, forced_high=fhi,
                         population_forced_mrad=(paired*select("forced")).mean(),
                         half_effect_separation_mrad=among(select("half")), half_low=slo, half_high=shi,
                         A1=status[0], A2=status[1], A3=status[2], A4=status[3],
                         joint="pass" if set(status) == {"pass"} else "fail" if "fail" in status else "NA",
                         reason=",".join(r for r, bad in (("zero_margin", margin == 0),
                                       ("no_match", count == 0), ("single_matched_parent", nmatch == 1))
                                       if bad)))
    return rows


def witnesses(case, s):
    records = []
    for task in range(1, 5):
        mask = s["pid"] % 4 == task-1
        tol = np.quantile(np.abs(s["aa"][mask]), .95)
        changed = disjoint(winners(s["J"], tol))
        strict = disjoint(winners(s["J"], None))
        for anti in ("PD", "backcalc", "conditional", "clamp", "free"):
            subset = mask & (s["anti"] == anti)
            recent = subset & s["exact"]
            isolated = recent & s["same_other"] & (s["z"] > 1e-9)
            def avg(k):
                return s[k][isolated].mean() if np.any(isolated) else None
            records.append(dict(case=case, task=task, antiwindup=anti, parents=len(set(s["pid"][subset])),
                                attempts=int(subset.sum()), exact_pairs=int(recent.sum()),
                                matched_parents=len(set(s["pid"][recent])), exact_strict=int((recent & strict).sum()),
                                exact_tied=int((recent & changed).sum()), isolated_pairs=int(isolated.sum()),
                                isolated_strict=int((isolated & strict).sum()), isolated_tied=int((isolated & changed).sum()),
                                mean_integral_gap_Nm=avg("z"), mean_half_effect_mrad=avg("half"),
                                mean_forced_regret_mrad=avg("forced"), tie_mrad=tol))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    size = BLOCK if args.pilot else 512
    with (ROOT/"results/p11_tasks.csv").open(encoding="utf-8") as f:
        old = {int(r["task"]): float(r["tie_mrad"]) for r in csv.DictReader(f)
               if r["firmware"] == "all" and r["ties"] == "tolerance"}
    rows, hidden, audit = [], [], []
    with locked(WORK):
        for case in CASES:
            d = source(case, size)
            s = summary(d)
            for task in range(1, 5):
                for law in ("all", "PD", "PID", "cascade"):
                    rows.extend(evaluate(case, s, task, law, old[task]))
            hidden.extend(witnesses(case, s))
            audit.append(dict(case=case, parents=size, histories=len(s["pid"])*2,
                              labels=len(s["pid"])*14, min_rad=d["labels"].min(), max_rad=d["labels"].max(),
                              peak_integral_Nm=np.max(np.abs(d["cut"][:, 5])),
                              input_sha=hashlib.sha256(d["rx"][:, :, 0].tobytes()).hexdigest(),
                              parameters_sha=hashlib.sha256(d["params"].tobytes()).hexdigest(),
                              goals_sha=hashlib.sha256(d["ref"].tobytes()).hexdigest(),
                              target_sha=hashlib.sha256(d["labels"].tobytes()).hexdigest()))
            del d
        for first in (0, 2):
            for key in ("input_sha", "parameters_sha", "goals_sha"):
                check(audit[first][key] == audit[first+1][key], "unpaired free control")
        suffix = "_pilot" if args.pilot else ""
        results = {name: save(name+suffix, rows_) for name, rows_ in
                   (("gate", rows), ("integral", hidden), ("audit", audit))}
        check(len(rows) == 128 and len(hidden) == 80, "missing gate row")
        record(WORK/f"score_{size}.done", dict(exit=0, code=plant.digest(Path(__file__)),
               source=plant.digest(WORK/f"completed_{size}.json"), results=results))
        for row in rows:
            if row["firmware"] == "all":
                print(*(row[k] for k in ("case", "task", "ties", "matched_pairs", "different",
                                          "A1", "A2", "A3", "A4")))


if __name__ == "__main__":
    main()
