"""AS-P13HM. Freeze the single changed menu, retain all original A/A tolerances."""
import argparse
import csv
import json
from pathlib import Path

from p13_contact_menu import (h, WORK, FREEZE, CASES, MENU, BLOCK, signature, np, check,
                              locked, plant, record, now)
from p13_contact_score import (STRATA, average, divide, draws, gates_for, ratio, save, tail)


def load(fold, code):
    root, size = CASES[fold]
    tag = json.loads((WORK/f"{fold}.done").read_text())
    check(tag["code"] == code and tag["exit"] == 0 and tag["root"] == root, "run signature")
    if fold == "repeat":
        check(tag["lock"] == plant.digest(FREEZE), "different gain lock")
    check(len(tag["jobs"]) == size//BLOCK, "incomplete jobs")
    parts = []
    for i, job in enumerate(tag["jobs"]):
        file = WORK/fold/f"block_{i*BLOCK:04}.npz"
        check(job == json.loads(file.with_suffix(".done").read_text()) and job["exit"] == 0
              and job["config"] == dict(begin=i*BLOCK, count=BLOCK, root=root, code=code)
              and not job["hardware"] and plant.digest(file) == job["sha256"], "block integrity")
        with np.load(file, allow_pickle=False) as d:
            parts.append({key: d[key] for key in d.files})
    fresh = sum(r["fresh_targets"] for r in tag["jobs"])
    check(fresh == size*56//(4 if fold == "dev" else 1), "unexpected label count")
    s = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    check(np.array_equal(s["pid"], np.arange(size).repeat(4)), "incomplete parent IDs")
    return s


def pairings(group, task, tol, counts):
    n = counts.shape[1]
    for label in ("strict", "tolerance"):
        conflict = h.gates.disjoint(h.gates.winners(group["J"], None if label == "strict" else tol))
        for name in ("shared", "noise", "clock_noise", "source", "extended"):
            key = label+"_"+name if name in ("source", "extended") else name+"_"+label
            matched = group[key].astype(bool)
            den = average(matched, n)
            hit = average(matched & conflict, n)
            parents = int((den > 0).sum())
            ratio_draws = divide(counts@hit, counts@den)
            lo, hi = h.gates.ci(ratio_draws) if parents >= 2 else (None, None)
            yield dict(task=task, ties=label, clock=name, parents=n, pairs=len(matched), matched=matched.sum(),
                       support_parents=parents, different=(matched & conflict).sum(),
                       rate=ratio(hit.sum(), den.sum()), low=lo, high=hi,
                       valid_draws=np.isfinite(ratio_draws).sum(),
                       common_source_since_228=group["common_since_228"].mean(),
                       earliest_source_median=np.median(group["earliest_source"]),
                       first_source_before_228=(group["earliest_source"] < 228).sum())


def scores(group, task, stage, tol, counts):
    n = len(np.unique(group["pid"]))
    supplied = {**group, "G0": group[stage+"_G0"], "G1": group[stage+"_G1"],
                "exact": group[stage+"_strict"], "approx": group[stage+"_tolerance"]}
    rows = []
    for law in STRATA:
        x = supplied if law == "all" else {k: v[group["law"] == law] for k, v in supplied.items()}
        for row in gates_for("free_native", task, law, x, tol, counts):
            match = x["exact"] if row["ties"] == "strict" else x["approx"]
            good = h.gates.winners(x["J"], None if row["ties"] == "strict" else tol)
            diff = match & h.gates.disjoint(good)
            extra = {}
            for k in ("G0", "G1"):
                chosen = x[stage+"_"+k+"_pick"]
                both = np.take_along_axis(good, chosen[:, :, None], axis=2).all((1, 2))
                same = chosen[:, 0] == chosen[:, 1]
                by_parent = average(x[k], n)
                extra[k+"_conflict_switch"] = (diff & ~same).sum()
                extra[k+"_conflict_both"] = (diff & both).sum()
                extra[k+"_top_1pct_mrad"] = tail(by_parent)
                extra[k+"_worst_parent_mrad"] = by_parent.max()
            component = x["G1"]-x["G0"]
            extra["conflict_A3_contribution_mrad"] = component[diff].sum()/len(component)
            extra["common_A3_contribution_mrad"] = component[match & ~diff].sum()/len(component)
            extra["unmatched_A3_contribution_mrad"] = component[~match].sum()/len(component)
            rows.append(dict(stage=stage, **row, **extra))
    return rows


def by_parent(s, task, tol):
    strict = h.gates.disjoint(h.gates.winners(s["J"], None))
    changed = h.gates.disjoint(h.gates.winners(s["J"], tol))
    for i, pid in enumerate(np.unique(s["pid"])):
        sl = slice(i*4, i*4+4)
        check(np.all(s["pid"][sl] == pid), "unaligned devices")
        J = s["J"][sl]
        regret = (J-J.min(-1, keepdims=True)).mean((0, 1))
        out = dict(parent=pid, task=task, pairs=4, mean_AA_mrad=s["aa"][sl].mean(),
                   oracle_mrad=J.min(2).mean(), **{f"fixed_{j}_mrad": v for j, v in enumerate(regret)})
        for stage in ("shared", "noise", "clock_noise", "source", "extended"):
            for label, conflict in (("strict", strict), ("tolerance", changed)):
                key = label+"_"+stage if stage in ("source", "extended") else stage+"_"+label
                matched = s[key][sl].astype(bool)
                out[stage+"_"+label] = matched.sum()
                out[stage+"_"+label+"_diff"] = (matched & conflict[sl]).sum()
        for k in ("shared_G0", "shared_G1", "noise_G0", "noise_G1"):
            out[k+"_mrad"] = s[k][sl].mean()
        yield out


def main(fold):
    root, size = CASES[fold]
    code = signature()
    scorer = plant.digest(Path(__file__))
    data = load(fold, code)
    limits = json.loads(h.LOCK.read_text())["AA95_mrad"]
    rows, timing, parents = [], [], []
    weights = draws(size//4)
    for task in range(1, 5):
        subset = data["pid"] % 4 == task-1
        s = {key: val[subset] for key, val in data.items()}
        tol = limits[f"free_native_{task}"]
        if fold == "dev":
            check(tol == np.quantile(abs(s["aa"]), .95), "changed anchor tolerances")
        for stage in ("shared", "noise"):
            rows.extend(scores(s, task, stage, tol, weights))
        timing.extend(pairings(s, task, tol, weights))
        parents.extend(by_parent(s, task, tol))
    check(len(rows) == 64 and len(timing) == 40 and len(parents) == size, "row count")
    if fold == "dev":
        with (h.ROOT/"results/p13_contact_dev_gate.csv").open(encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["case"] == "free_native"]
        lookup = {(r["task"], r["firmware"], r["ties"]): r for r in old}
        for r in rows:
            if r["stage"] == "shared" and r["task"] != 1:
                q = lookup[str(r["task"]), r["firmware"], r["ties"]]
                for key in ("matched", "different", "joint", "A1", "A2", "A3", "A4"):
                    check(q[key] == str(r[key]), "unchanged menu mismatch")
                for key in ("H_mrad", "G0_mrad", "G1_mrad", "A3_margin_mrad"):
                    check(np.isclose(float(q[key]), r[key], atol=1e-8, rtol=1e-8), "unchanged loss mismatch")
    hashes = {key: save(f"menu_{fold}_{key}", table) for key, table in
              (("gate", rows), ("clock", timing), ("parents", parents))}
    if fold == "dev":
        config = dict(code=code, scorer=scorer, seed=root, menu=list(MENU), n=512, outputs=hashes,
                      AA95_mrad={k: v for k, v in limits.items() if k.startswith("free_native_")},
                      paired_clock="shared", independent_noise="B after tick 200",
                      parent_bootstrap=10000, bootstrap_seed=111217, hardware=False,
                      repeat_root=13121652, repeat_n=4096, dev=plant.digest(WORK/"dev.done"))
        if FREEZE.is_file():
            check(config == json.loads(FREEZE.read_text()), "refuse changed freeze")
        else:
            record(FREEZE, config)
    record(WORK/f"scored_{fold}.json", dict(results=hashes, updated=now(), exit=0,
                                           code=code, scorer=scorer, hardware=False))
    for r in rows:
        if r["firmware"] == "all":
            print(*(r[k] for k in ("stage", "task", "ties", "max_share", "matched", "different",
                                    "A1", "A2", "A3", "A4", "joint")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=CASES)
    with locked(WORK/"score"):
        main(parser.parse_args().fold)
