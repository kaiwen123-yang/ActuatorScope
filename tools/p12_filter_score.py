"""AS-P12HF. Development gate scores and exhaustive system-state and regret partitions."""
import argparse
import csv
import json
from pathlib import Path

from p12_filter import ROOT, VARIANTS, CASES, BLOCK, WORK, gates, base, check, np, plant, signature
from p11_dag import locked, record


def save(group, rows, suffix):
    out = ROOT/"results"/f"p12_filter_{group}{suffix}.csv"
    out.parent.mkdir(exist_ok=True)
    temp = out.with_suffix(".pending")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: "NA" if x is None else format(x, ".10g")
                        if isinstance(x, (float, np.floating)) else x for k, x in row.items()})
    temp.replace(out)
    return plant.digest(out)


def read(case, version, size, meta):
    blocks = []
    for k in range(0, size, BLOCK):
        path = WORK/case/f"{version}_{k:03}.npz"
        tag = json.loads(path.with_suffix(".done").read_text())
        check(tag == meta[case, version, k] and tag["exit"] == 0 and tag["sha256"] == plant.digest(path),
              "unverified filter block")
        with np.load(path, allow_pickle=False) as archive:
            blocks.append({key: archive[key] for key in archive.files})
    s = {key: np.concatenate([r[key] for r in blocks]) for key in blocks[0]}
    check(np.array_equal(s["pid"], np.arange(size).repeat(4)), "development sampling")
    return s


def aggregate(states, task, case, version, old, law):
    rows = gates.evaluate(case, states, task, law, old)
    return [dict(reference=version, **row) for row in rows]


def diagnostics(s, case, version, task):
    task_mask = s["pid"] % 4 == task-1
    sets = np.quantile(abs(s["aa"][task_mask]), .95)
    strict = gates.winners(s["J"], None)
    tied = gates.winners(s["J"], sets)
    strict_conflict, tied_conflict = gates.disjoint(strict), gates.disjoint(tied)
    delta = s["G1"]-s["G0"]
    pressed = s["clip"][:, :, 180:].any(-1).all(-1)
    still = s["clip"][:, :, -1].all(-1)

    def avg(mask, array):
        return array[mask].mean() if mask.any() else None

    def belongs(key, mask):
        return len(set(s["pid"][mask & key]))

    def decision(group, rule, match, conflict, good):
        parts = (("unmatched", group & ~match), ("shared", group & match & ~conflict),
                 ("conflict", group & match & conflict))
        check(np.array_equal(sum(flag.astype(int) for _, flag in parts), group.astype(int)),
              "loss partition")
        for part, take in parts:
            row = dict(ties=rule, subset=part, parents=belongs(take, group), pairs=take.sum(),
                       population=group.sum(), share=take.sum()/group.sum(),
                       G0_regret_mrad=avg(take, s["G0"]), G1_regret_mrad=avg(take, s["G1"]),
                       G1_minus_G0_mrad=avg(take, delta), contribution_mrad=delta[take].sum()/group.sum(),
                       forced_mrad=avg(take, s["forced"]) if part != "unmatched" else None)
            for name in ("G0", "G1"):
                chosen = s[name+"_action"]
                ok = np.take_along_axis(good, chosen[:, :, None], axis=2).all((1, 2))
                row[name+"_switch"] = int(s[name+"_switch"][take].sum())
                row[name+"_both_optimal"] = int(ok[take].sum())
            yield row

    causes, contributions = [], []
    exact = task_mask & s["exact"]
    # State equality refers to the physical state, never quantized values.
    # Speed bins are a second marginal split, not extra samples.
    for axis, groups in (("state", {key: s["state"] == j for j, key in enumerate(
                             ["equal", "reference_only", "integral_only", "both", "other"])}),
                         ("rate", {str(v): s["speed"] == v for v in (5, 12, 10000)}),
                         ("filter", {str(v): s["alpha"] == v for v in (1., .45, .22)})):
        check(np.all(sum(flag.astype(int) for flag in groups.values()) == 1), "missing state")
        for key, flag in groups.items():
            take = exact & flag
            causes.append(dict(reference=version, case=case, task=task, partition=axis, stratum=key,
                               attempts=int((task_mask & flag).sum()), parents=belongs(flag, exact),
                               exact_pairs=int(take.sum()), strict_diff=int(strict_conflict[take].sum()),
                               tied_diff=int(tied_conflict[take].sum()), tie_mrad=sets,
                               both_clipped=int(pressed[take].sum()),
                               both_still_clipped=int(still[take].sum()),
                               clipped_tied_diff=int((pressed & tied_conflict & take).sum()),
                               mean_pos_gap_mrad=avg(take, s["position_gap_mrad"]),
                               mean_vel_gap_rad_s=avg(take, s["velocity_gap_rad_s"]),
                               mean_filter_gap_mrad=avg(take, s["filter_gap_mrad"]),
                               mean_integral_gap_Nm=avg(take, s["z"]),
                               mean_forced_mrad=avg(take, s["forced"]),
                               mean_half_action_mrad=avg(take, s["half"]),
                               G0_speed_match=avg(take, s["speed_est"] == s["speed"][:, None]),
                               G0_accel_match=avg(take, s["accel_est"] == s["accel"][:, None])))
    for law in ("all", "PD", "PID", "cascade"):
        limit = task_mask & (True if law == "all" else s["law"] == law)
        for rule, match, conflict, good in (("strict", s["exact"], strict_conflict, strict),
                                            ("tolerance", s["approx"], tied_conflict, tied)):
            parts = list(decision(limit, rule, match, conflict, good))
            check(abs(sum(r["contribution_mrad"] for r in parts)-delta[limit].mean()) < 1e-9,
                  "A3 decomposition")
            contributions.extend(dict(reference=version, case=case, task=task, firmware=law, **r)
                                 for r in parts)
    return causes, contributions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents", type=int, choices=(32, 128, 512), required=True)
    size = p.parse_args().parents
    marker = WORK/f"done_{size}.json"
    info = json.loads(marker.read_text())
    check(info["code"] == signature() and info["exit"] == 0 and not info["hardware"]
          and info["source"] == plant.digest(base.WORK/"completed_512.json"), "required stage missing")
    jobs = {(r["case"], r["version"], r["begin"]): r for r in info["tasks"]}
    check(len(jobs) == len(info["tasks"]) == size//BLOCK*len(CASES)*len(VARIANTS), "partial study")
    with (ROOT/"results/p11_tasks.csv").open(encoding="utf-8") as f:
        previous = {int(r["task"]): float(r["tie_mrad"]) for r in csv.DictReader(f)
                    if r["firmware"] == "all" and r["ties"] == "tolerance"}
    rows, causes, parts = [], [], []
    for case in CASES:
        for version in VARIANTS:
            s = read(case, version, size, jobs)
            for task in range(1, 5):
                for law in ("all", "PD", "PID", "cascade"):
                    rows.extend(aggregate(s, task, case, version, previous[task], law))
                records, losses = diagnostics(s, case, version, task)
                causes.extend(records)
                parts.extend(losses)
    check(len(rows) == 512 and len(causes) == 704 and len(parts) == 1536, "result dimensions")
    if size == 512:
        # Reusing H gives identical physics and G1. G0 deliberately has the same
        # unknown filter bank as every other condition in this diagnostic.
        with (ROOT/"results/p12_alt_gate.csv").open(encoding="utf-8") as f:
            h = list(csv.DictReader(f))
        direct = [r for r in rows if r["reference"] == "direct"]
        check(len(h) == len(direct), "missing direct row")
        for a, b in zip(h, direct):
            for key in ("case", "firmware", "task", "ties", "matched_pairs", "different", "A1", "A2", "A4"):
                check(a[key] == str(b[key]), "H direct control changed")
            for key in ("H_mrad", "G1_mrad", "MDD_mrad", "tie_mrad"):
                check(np.isclose(float(a[key]), b[key], atol=1e-9, rtol=1e-8), "H measurement mismatch")
    suffix = "" if size == 512 else f"_{size}"
    with locked(WORK/"scores"):
        results = {"gate": save("gate", rows, suffix)}
        if size == 512:
            results["states"] = save("states", causes, suffix)
            results["partition"] = save("partition", parts, suffix)
        record(WORK/f"score_{size}.done", dict(exit=0, source=plant.digest(marker),
               scorer=plant.digest(Path(__file__)), tables=results))
    for r in rows:
        if r["reference"] == "native" and r["firmware"] == "all":
            print(*(r[k] for k in ("case", "task", "ties", "matched_pairs", "different",
                  "A1", "A2", "A3", "A4", "joint")))


if __name__ == "__main__":
    main()
