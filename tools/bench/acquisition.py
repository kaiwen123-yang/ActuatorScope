"""AS-P11IB. Stream already captured, anonymous angle-reference logs into paired scoring.

The importer can only read files. There is no driver, telemetry socket or TX path.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tools.bench.repeat import TOLERANCE, evaluate, simulate
from tools.bench.replay import ROOT, align, check, read_csv, write_table


def consume(folder, sync_limit_s, gap_limit_s):
    """A complete planned design is required. Aborts remain in the denominator."""
    check(np.isfinite([sync_limit_s, gap_limit_s]).all() and min(sync_limit_s, gap_limit_s) > 0,
          "invalid clock or gap threshold")
    trials = read_csv(folder/"trials.csv")
    ids = [r["run_id"] for r in trials]
    check(len(trials) == len(set(ids)) > 0, "duplicate run or empty experiment")
    for field in ("device_id", "config_id", "mode", "calibration_id", "ref_sensor"):
        labels = {r[field] for r in trials}
        check(len(labels) == 1 and not labels.intersection({"NA", ""}), "mixed hardware or reference")
    check(all(r["coordinate"] == "q_load_ref" and r["units"] == "rad" for r in trials),
          "unverified load-side reference")
    days = sorted({int(r["day_id"]) for r in trials})
    blocks = sorted({r["block_id"] for r in trials})
    dims = (len(days), len(blocks), 4, 3)
    order = np.full(dims, -1, int)
    complete = np.zeros(dims, bool)
    before = np.full(dims+(3,), np.nan)
    goal = np.full((len(blocks), 200), np.nan)
    q = np.full(dims+(200,), np.nan)
    for r in read_csv(folder/"goals.csv"):
        b, k = blocks.index(r["block_id"]), int(r["tick_ms"])-1
        check(0 <= k < 200 and np.isnan(goal[b, k]), "target grid")
        goal[b, k] = 1000*float(r["q_goal_rad"])
    check(np.all(np.isfinite(goal)), "incomplete target")
    pulses = defaultdict(list)
    for row in read_csv(folder/"sync.csv"):
        pulses[(int(row["day_id"]), row["clock_id"])].append(row)
    entries, reason = {}, Counter()
    worst, seen = [], set()
    for r in trials:
        day, rid = int(r["day_id"]), r["run_id"]
        rep, slot = int(r["repeat_id"]), int(r["slot"])
        check(0 <= rep < 4 and 0 <= slot < 3, "attempt index")
        idx = (days.index(day), blocks.index(r["block_id"]), rep, slot)
        check(order[idx] == -1, "duplicate attempt")
        order[idx] = int(r["plan_id"])
        cut = float(r["t_decision"])
        check(np.isfinite(cut), "missing decision time")
        # Reset eligibility is assessed before using any status or measurement response.
        if float(r["pre_available"]) <= cut:
            before[idx] = [float(r[k]) for k in ("pre_q_mrad", "pre_v_rad_s", "board_temp")]
        if r["status"] != "complete":
            reason["logged_abort"] += 1
            continue
        try:
            clock = align(pulses[(day, r["clock_id"])], sync_limit_s, cutoff=cut)
        except ValueError:
            reason["bad_sync"] += 1
            continue
        worst.append(clock.worst_s)
        entries[rid] = (idx, cut, clock, r)
    check((order >= 0).all(), "missing planned trial row")
    known = set(ids)
    with (folder/"reference.csv").open(encoding="utf-8-sig", newline="") as f:
        for rid, group in groupby(csv.DictReader(f), key=lambda r: r["run_id"]):
            check(rid in known and rid not in seen, "unknown or split reference stream")
            seen.add(rid)
            if rid not in entries:
                continue
            idx, cut, clock, trial = entries[rid]
            raw = list(group)
            check(all(r[k] == trial[k] for r in raw for k in ("clock_id", "calibration_id", "ref_sensor")),
                  "incorrect reference identity")
            ticks = np.array([float(r["t_ref_angle"]) for r in raw])
            data = np.array([float(r["q_load_ref"]) for r in raw])
            t = clock.host(ticks)-cut
            if (len(t) < 2 or not np.all(np.isfinite([t, data])) or t[0] > .001 or t[-1] < .2
                    or np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > gap_limit_s):
                reason["bad_window"] += 1
                continue
            q[idx] = 1000*np.interp(np.arange(1, 201)*.001, t, data)
            complete[idx] = True
    reason["reference_absent"] = len(set(entries)-seen)
    check(sum(reason.values()) + complete.sum() == order.size, "unaccounted attempt")
    meta = dict(**{k: reason[k] for k in ("logged_abort", "bad_sync", "bad_window", "reference_absent")},
                unusable_trials=sum(reason.values()),
                worst_sync_us=max(worst)*1e6 if worst else None)
    return dict(order=order, before=before, complete=complete, q_mrad=q, ref_mrad=goal,
                day_id=days, block_id=blocks), meta


def fixtures(folder, source, faults):
    def export(path, rows):
        # Timestamps that enter the fit need full float precision, unlike display tables.
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    days, blocks, _, _ = source["order"].shape
    rate, bias = 1.000061, -.025
    clock = lambda t: (t-bias)/rate
    pulses, trials = [], []
    for d in range(days):
        for i in range(7):
            t = .1*i
            pulses.append(dict(day_id=d, clock_id="ref", sync_event=i, local_s=clock(t),
                               host_s=t, t_available=(500 if faults and d == 0 and i >= 3 else t+.001)))
    export(folder/"sync.csv", pulses)
    export(folder/"goals.csv", [dict(block_id=f"B{b:02}", tick_ms=k+1, q_goal_rad=v/1000)
                for b, row in enumerate(source["ref_mrad"]) for k, v in enumerate(row)])
    count = 0
    with (folder/"reference.csv").open("w", encoding="utf-8", newline="") as f:
        stream = csv.writer(f)
        stream.writerow("run_id clock_id calibration_id ref_sensor t_ref_angle q_load_ref".split())
        for run, idx in enumerate(np.ndindex(source["order"].shape)):
            d, b, r, s = idx
            ok = source["complete"][idx]
            t = 1. + (b*12 + r*3 + s)*.5
            drift, speed, temp = source["before"][idx]
            if ok and d == 1:
                count += 1
            late = faults and ok and d == 1 and count == 1
            trials.append(dict(run_id=run, day_id=d, block_id=f"B{b:02}", repeat_id=r, slot=s,
                               plan_id=source["order"][idx], device_id="synthetic",
                               config_id="sim1", mode="sim", calibration_id="fixture",
                               ref_sensor="mock_ref", coordinate="q_load_ref", units="rad",
                               clock_id="ref", status="complete" if ok else "interrupted",
                               t_decision=t, pre_available=t+.002 if late else t-.001,
                               pre_q_mrad=drift, pre_v_rad_s=speed, board_temp=temp))
            if not ok or (faults and d == 1 and count == 2):
                continue
            trace = np.pad(source["q_mrad"][idx]/1000, 1, mode="edge")
            for k, v in enumerate(trace):
                if faults and d == 1 and count == 3 and 50 <= k <= 55:
                    continue
                stream.writerow([run, "ref", "fixture", "mock_ref", clock(t+k*.001), v])
    export(folder/"trials.csv", trials)


def run(out):
    rows = []
    for n, loads, faults in ((4, 2, False), (4, 2, True), (16, 4, False)):
        source = simulate(311230+n, n, loads, weak=False)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixtures(folder, source, faults)
            data, info = consume(folder, .0005, .0015)
            good = data["complete"]
            info["worst_replay_mrad"] = np.abs(data["q_mrad"][good]-source["q_mrad"][good]).max()
            if faults:
                check(info["bad_sync"] > 0 and info["reference_absent"] == info["bad_window"] == 1,
                      "fault accounting")
                check(np.all(~data["complete"][0]), "late pulse used")
                check(np.isnan(data["before"]).sum() == 3, "late pre-state used")
            else:
                np.testing.assert_array_equal(data["complete"], source["complete"])
                np.testing.assert_array_equal(data["order"], source["order"])
                np.testing.assert_allclose(data["q_mrad"][good], source["q_mrad"][good],
                                           atol=1e-8, rtol=0)
            report = evaluate(data, TOLERANCE, "synthetic_fault" if faults else "synthetic_csv", 111217)
            # In the general scorer all unusable attempts are excluded and grouped together.
            check(report.pop("aborted_trials") == info["unusable_trials"], "denominators")
            rows.append(dict(**report, **info))
            tests = read_csv(folder/"trials.csv")
            tests[0]["coordinate"] = "tau_iq_proxy"
            write_table(folder/"trials.csv", tests)
            try:
                consume(folder, .0005, .0015)
            except ValueError as exc:
                check(str(exc) == "unverified load-side reference", "wrong negative control")
            else:
                raise AssertionError("proxy accepted as independent reference")
    write_table(out/"p11_bench_acquisition.csv", rows)
    print("CSV replay:", [(r["trials"], r["unusable_trials"], r["eval_blocks"]) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--logs", type=Path, help="controlled offline CSV directory")
    p.add_argument("--sync-limit-s", type=float)
    p.add_argument("--gap-limit-s", type=float)
    p.add_argument("--tolerance", type=float, nargs=3)
    args = p.parse_args()
    if args.logs:
        if not args.tolerance or not args.sync_limit_s or not args.gap_limit_s:
            p.error("supply synchronization, gap and reset thresholds for the actual setup")
        samples, accounting = consume(args.logs, args.sync_limit_s, args.gap_limit_s)
        measured = evaluate(samples, np.array(args.tolerance), "recorded_unverified", 111217)
        measured.pop("aborted_trials")
        print(dict(**measured, **accounting))
    else:
        run(args.out)
