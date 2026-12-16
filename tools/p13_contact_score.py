"""AS-P13H. Parent-clustered scores, fixed tolerance, omitted-parent and tail checks."""
import argparse
import csv
import json
from pathlib import Path

from p13_contact import (WORK, ROOT, LOCK, SEED, SPLITS, CASES, BLOCK, METHODS,
                         check, np, plant, gates, locked, record, signature, now)

STRATA = ("all", "PD", "PID", "cascade")
COMPARISONS = {"G0": "G1", "G1": "G0", "full4": "G0", "order": "unseen_order",
               "bit": "order", "erase": "order", "unseen_order": "order"}


def save(name, rows):
    path = ROOT/"results"/f"p13_contact_{name}.csv"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: "NA" if v is None else format(v, ".10g")
                        if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    tmp.replace(path)
    return plant.digest(path)


def read(fold, case, code):
    start, end = SPLITS[fold]
    sig = json.loads((WORK/f"{fold}.done").read_text())
    check(sig["exit"] == 0 and sig["root"] == SEED and sig["fold"] == fold and sig["code"] == code,
          "unverified simulation")
    if fold == "repeat":
        check(sig["lock"] == plant.digest(LOCK), "repeat protocol changed")
    jobs = {(job["config"]["name"], job["config"]["begin"]): job for job in sig["jobs"]}
    check(len(jobs) == len(sig["jobs"]) == len(CASES)*(end-start)//BLOCK, "manifest")
    chunks = []
    for i in range(start, end, BLOCK):
        path = WORK/case/f"block_{i:04}.npz"
        tag = json.loads(path.with_suffix(".done").read_text())
        check(tag == jobs[case, i] and tag["exit"] == 0 and tag["config"]["code"] == code
              and not tag["hardware"] and tag["sha256"] == plant.digest(path), "block SHA")
        with np.load(path, allow_pickle=False) as data:
            chunks.append({k: data[k] for k in data.files})
    result = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    check(np.array_equal(result["pid"], np.arange(start, end).repeat(4)), "dropped or duplicated parent")
    return result


def average(x, n):
    return x.reshape(n, -1).mean(1)


def ratio(x, y):
    return None if not y else x/y


def divide(x, y):
    return np.divide(x, y, out=np.full(y.shape, np.nan), where=y > 0)


def tail(x):
    count = int(np.ceil(len(x)*.01))
    return np.sort(x)[-count:].mean()


def draws(n):
    samples = np.random.default_rng(111217).integers(0, n, (10_000, n))
    w = np.zeros((len(samples), n))
    np.add.at(w, (np.arange(len(samples))[:, None], samples), 1.)
    return w


def gates_for(case, task, firmware, records, tol, counts):
    s = records
    n = len(np.unique(s["pid"]))
    m = len(s["pid"])
    check(m % n == 0 and np.all(np.unique(s["pid"], return_counts=True)[1] == m//n), "unbalanced groups")
    weights = counts/n
    leave = (np.ones((n, n))-np.eye(n))/(n-1)
    costs = s["J"]
    oracle = costs.min(-1)
    centered = costs-oracle[:, :, None]
    regrets = centered.reshape(n, -1, 7).mean(1)
    fixed = regrets.mean(0)
    h = fixed.min()
    aa = average(s["aa"], n)
    mdd = 2.8*aa.std(ddof=1)/np.sqrt(n)
    diff = average(s["G1"]-s["G0"], n)
    gap = diff.mean()-.2*h
    h_boot = (weights@regrets).min(1)
    loo_h = (leave@regrets).min(1)
    loo_gap = leave@diff-.2*loo_h
    sigma2 = np.maximum(0., weights@(aa**2)-(weights@aa)**2)
    mdd_boot = 2.8*np.sqrt(sigma2/(n-1))
    loo_var = np.maximum(0., leave@(aa**2)-(leave@aa)**2)
    loo_mdd = 2.8*np.sqrt(loo_var/(n-2))
    h_ci = gates.ci(h_boot)
    power_ci = gates.ci(h_boot-10*mdd_boot)
    gap_ci = gates.ci(weights@diff-.2*h_boot)
    output = []
    for label, threshold, match in (("strict", None, s["exact"]), ("tolerance", tol, s["approx"])):
        optimal = gates.winners(costs, threshold)
        fractions = (optimal/optimal.sum(-1, keepdims=True)).reshape(n, -1, 7).mean(1)
        share = fractions.mean(0)
        winner_boot = (weights@fractions).max(1)
        winner_ci = gates.ci(winner_boot)
        loo_top = (leave@fractions).max(1)
        conflict = gates.disjoint(optimal) & match
        matched_total, mismatch = int(match.sum()), int(conflict.sum())
        supported = len(set(s["pid"][match]))
        rate = ratio(mismatch, matched_total)
        den = average(match, n)
        num = average(conflict, n)
        den_boot = counts@den
        ratio_boot = divide(counts@num, den_boot)
        loo_rate = divide(leave@num, leave@den)
        forced = average(match*s["forced"], n)
        half = average(match*s["half"], n)
        rate_ci = gates.ci(ratio_boot) if supported >= 2 else (None, None)
        forced_ci = gates.ci(divide(counts@forced, den_boot)) if supported >= 2 else (None, None)
        half_ci = gates.ci(divide(counts@half, den_boot)) if supported >= 2 else (None, None)
        verdicts = [share.max() <= .5, h >= 10*mdd if mdd > 0 else None,
                    gap >= 0 if h > 0 else None, rate >= .10 if rate is not None else None]
        verdict = ["NA" if x is None else "pass" if x else "fail" for x in verdicts]
        loo_pass = ((loo_top <= .5) & (loo_h >= 10*loo_mdd) & (loo_mdd > 0)
                    & (loo_h > 0) & (loo_gap >= 0) & (loo_rate >= .10))
        output.append(dict(case=case, task=task, firmware=firmware, ties=label, parents=n,
             histories=m*2, pairs=m, menu_equal=m, early_indistinguishable=0, matched=matched_total,
             unmatched=m-matched_total, matched_parents=supported, different=mismatch, A4_rate=rate,
             A4_low=rate_ci[0], A4_high=rate_ci[1], valid_draws=np.isfinite(ratio_boot).sum(),
             tie_mrad=threshold or 0., max_share=share.max(), share_low=winner_ci[0], share_high=winner_ci[1],
             **{f"opt_{i}": value for i, value in enumerate(share)}, oracle_mrad=oracle.mean(),
             fixed=fixed.argmin(), H_mrad=h, H_low=h_ci[0], H_high=h_ci[1], MDD_mrad=mdd,
             A2_margin_low=power_ci[0], A2_margin_high=power_ci[1],
             G0_mrad=s["G0"].mean(), G1_mrad=s["G1"].mean(), ratio_H=ratio(diff.mean(), h),
             A3_margin_mrad=gap, A3_low=gap_ci[0], A3_high=gap_ci[1],
             forced_mrad=ratio(forced.mean(), den.mean()), forced_low=forced_ci[0],
             forced_high=forced_ci[1], population_forced_mrad=forced.mean(),
             half_action_mrad=ratio(half.mean(), den.mean()), half_low=half_ci[0], half_high=half_ci[1],
             loo_max_share=loo_top.max(), loo_min_A2=(loo_h-10*loo_mdd).min(),
             loo_min_A3=loo_gap.min(), loo_max_A3=loo_gap.max(),
             loo_min_A4=np.nanmin(loo_rate) if supported >= 2 else None,
             loo_max_A4=np.nanmax(loo_rate) if supported >= 2 else None,
             loo_joint_pass=loo_pass.sum(), loo_invalid_A4=(~np.isfinite(loo_rate)).sum(),
             A1=verdict[0], A2=verdict[1], A3=verdict[2], A4=verdict[3],
             joint="pass" if set(verdict) == {"pass"} else "fail" if "fail" in verdict else "NA",
             missing="no_matches" if not supported else "one_parent" if supported == 1 else
                     "zero_H" if not h else ""))
    return output


def controls(case, task, values, tol, counts):
    n = counts.shape[1]
    rows = []
    strict = values["exact"]
    conflict = strict & gates.disjoint(gates.winners(values["J"], tol))
    denominator = average(strict, n)
    for method in METHODS:
        reference = COMPARISONS[method]
        raw = values[method+"_loss"]
        loss = average(raw, n)
        d = loss-average(values[reference+"_loss"], n)
        low, high = gates.ci(counts@d/n)
        loo = (d.sum()-d)/(n-1)
        # Lower-bound comparison is valid only for exactly equal short inputs.
        matched_diff = average(strict*(raw-values["forced"]), n)
        bound = divide(counts@matched_diff, counts@denominator)
        lo, hi = gates.ci(bound) if (denominator > 0).sum() >= 2 else (None, None)
        choice = values[method+"_action"]
        switches = choice[:, 0] != choice[:, 1]
        if method in ("erase", "unseen_order"):
            check(not switches.any() and (raw >= values["forced"]-1e-10).all(), "same-action bound")
        rows.append(dict(case=case, task=task, method=method, reference=reference,
                         parents=n, pairs=len(raw), regret_mrad=loss.mean(), track_mrad=values[method+"_tracking"].mean(),
                         diff_mrad=d.mean(), low=low, high=high, loo_min=loo.min(), loo_max=loo.max(),
                         peak_parent_mrad=loss.max(), top_1pct_count=int(np.ceil(n*.01)), top_1pct_mrad=tail(loss),
                         matched=strict.sum(), matched_parents=np.count_nonzero(denominator),
                         switches=(strict & switches).sum(), nontie_conflict=conflict.sum(),
                         conflict_switches=(switches & conflict).sum(), matched_minus_bound_mrad=ratio(
                             matched_diff.mean(), denominator.mean()), bound_low=lo, bound_high=hi))
    return rows


def mechanisms(case, task, sample, tol):
    equal = sample["exact"]
    different = gates.disjoint(gates.winners(sample["J"], tol))
    for code, name in enumerate(("equal", "reference", "integral", "both", "other")):
        mask = sample["state"] == code
        matched = equal & mask
        changed = matched & different
        if code == 0:
            check(not changed.any(), "equal trajectory conflict")
        yield dict(case=case, task=task, state=name, parents=len(set(sample["pid"][mask])),
                   attempts=mask.sum(), matched=matched.sum(), matched_parents=len(set(sample["pid"][matched])),
                   common_plateau=(sample["held_plateau"] & matched).sum(),
                   nontie_changes=changed.sum(), plateau_changes=(changed & sample["held_plateau"]).sum(),
                   forced_mrad=ratio(sample["forced"][matched].sum(), matched.sum()),
                   ref_gap_mrad=ratio(sample["ref_gap_mrad"][matched].sum(), matched.sum()),
                   v_gap_rad_s=ratio(sample["v_gap_rad_s"][matched].sum(), matched.sum()),
                   z_gap_Nm=ratio(sample["z"][matched].sum(), matched.sum()))


def parent_scores(case, task, values, tol):
    strict = values["exact"]
    approx = values["approx"]
    argmin = gates.disjoint(gates.winners(values["J"], None))
    conflict = gates.disjoint(gates.winners(values["J"], tol))
    for pid in np.unique(values["pid"]):
        mask = values["pid"] == pid
        cost = values["J"][mask]
        reg = (cost-cost.min(2, keepdims=True)).mean((0, 1))
        yield dict(case=case, task=task, parent=pid, attempts=mask.sum(),
                   direction=values["orientation"][mask][0], strict=(strict & mask).sum(),
                   strict_diff=(strict & argmin & mask).sum(), exact_nontie=(strict & conflict & mask).sum(),
                   tolerance=(approx & mask).sum(), tol_diff=(approx & conflict & mask).sum(),
                   strict_forced_sum_mrad=values["forced"][strict & mask].sum(),
                   mean_AA_mrad=values["aa"][mask].mean(),
                   **{f"fixed_{i}_mrad": val for i, val in enumerate(reg)},
                   **{k+"_mrad": values[k+"_loss"][mask].mean() for k in METHODS})


def main(fold):
    code = signature()
    scorer = plant.digest(Path(__file__))
    start, end = SPLITS[fold]
    counts = draws((end-start)//4)
    limits = {}
    if fold == "repeat":
        frozen = json.loads(LOCK.read_text())
        check(frozen["code"] == code and frozen["scorer"] == scorer and
              frozen["dev"] == plant.digest(WORK/"dev.done"), "development lock")
        limits = frozen["AA95_mrad"]
    rows, scores, states, units = [], [], [], []
    for name in CASES:
        data = read(fold, name, code)
        for task in range(1, 5):
            take = data["pid"] % 4 == task-1
            group = {k: v[take] for k, v in data.items()}
            key = name+"_"+str(task)
            if fold != "repeat":
                limits[key] = float(np.quantile(abs(group["aa"]), .95))
            tol = limits[key]
            for law in STRATA:
                subset = group if law == "all" else {k: v[group["law"] == law] for k, v in group.items()}
                rows.extend(gates_for(name, task, law, subset, tol, counts))
            scores.extend(controls(name, task, group, tol, counts))
            states.extend(mechanisms(name, task, group, tol))
            units.extend(parent_scores(name, task, group, tol))
    check(len(rows) == 128 and len(scores) == 112 and len(states) == 80 and len(units) == 4*(end-start),
          "missing score cells")
    hashes = {}
    for suffix, result in (("gate", rows), ("controls", scores), ("states", states), ("parents", units)):
        hashes[suffix] = save(f"{fold}_{suffix}", result)
    if fold == "dev":
        cfg = dict(code=code, scorer=scorer, root=SEED, dev=plant.digest(WORK/"dev.done"),
                   repeat=SPLITS["repeat"], AA95_mrad=limits, methods=list(METHODS),
                   main="G1_minus_G0", primary="native", feedback="1-3 ms, no added delay",
                   hardware=False, bootstrap=10000, bootstrap_seed=111217, outputs=hashes)
        if LOCK.exists():
            check(json.loads(json.dumps(cfg)) == json.loads(LOCK.read_text()), "different existing lock")
        else:
            record(LOCK, cfg)
    record(WORK/f"{fold}_score.done", dict(exit=0, scorer=scorer, code=code, outputs=hashes,
                                          manifest=plant.digest(WORK/f"{fold}.done"), time=now()))
    for r in rows:
        if r["firmware"] == "all":
            print(*(r[k] for k in ("case", "task", "ties", "matched", "different", "A1", "A2", "A3", "A4", "joint")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fold", choices=SPLITS)
    with locked(WORK/"scoring"):
        main(cli.parse_args().fold)
