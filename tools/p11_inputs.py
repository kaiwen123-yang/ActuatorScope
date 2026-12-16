"""Offline data contracts only. Never imports a device SDK or sends a command."""
import argparse
import csv
from itertools import permutations
from math import isclose
from pathlib import Path
from statistics import stdev

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def joint():
    fields = rows("experiments/phase1/bench_channels.csv")
    names = {row["field"] for row in fields}
    required = ("device_id parent_id plan_id repeat_id clock_id sync_event t_decision "
                "target_sent t_tx t_rx t_available t_source q_load_ref t_ref_angle "
                "tau_shaft_ref t_ref_torque tau_iq_proxy status").split()
    check(len(names) == len(fields) and set(required) <= names, "bench fields")
    # Synthetic paired block means only, not a power estimate for real hardware.
    paired = [0.03, -0.04, 0.01, 0., 0.01, 0., -0.02, 0.01]
    mdd = 2.80 * stdev(paired) / len(paired)**.5
    check(isclose(mdd, 2.80 * (.0032 / (7 * 8))**.5, rel_tol=1.e-10), "synthetic paired MDD")
    print(f"PASS: {len(fields)} bench fields, synthetic paired MDD arithmetic. "
          "No measurements or device I/O.")


def arm():
    raw = rows("results/p09_external/piper_audit.csv")
    check({r["id"] for r in raw} == set("ABCDZ") and len(raw) == 5, "PiPER-L/Z1 files")
    x = rows("results/p09_external/piper_scores.csv")
    keys = {(r["train"], r["eval_file"], r["method"]) for r in x}
    known = ("hold", "cv", "D", "S")
    extra = ("shift", "DG", "SG")
    check(len(x) == 42 and keys == {(a, b, m) for a, b in permutations("ABC", 2)
                                     for m in known+extra}, "PiPER-L directions")
    check(all(int(r["n_eval"]) == 116 for r in x), "window count")
    print("PASS: PiPER-L 6 directions x (4 history + 3 recorded-goal methods). "
          "Existing summaries only. No PiPER-H measurement.")


def public():
    x = rows("results/p09_segments.csv")
    check(len(x) == 80, "NAD table")
    for arm_id, n in (("omx", 633), ("so101", 495)):
        s = {r["stratum"]: r for r in x if r["scope"] == "all"
             and r["arm"] == arm_id and r["split"] == "motion"
             and float(r["threshold_mrad"]) == 5}
        groups = ["LL", "LH", "HL", "HH"]
        check(sum(int(s[g]["windows"]) for g in groups) ==
              int(s["all"]["windows"]) == n, arm_id+" window count")
        for key in ("hold", "velocity", "diff", "ridge9_d", "history_gate"):
            check(isclose(sum(float(s[g][key+"_sse_share"]) for g in groups),
                          1., abs_tol=1.e-8), key+" sum of shares")
    print("PASS: NAD 80 summary rows and two cross-motion partitions. No raw-file replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    checks = {"joint": joint, "arm": arm, "public": public}
    parser.add_argument("kind", choices=checks)
    checks[parser.parse_args().kind]()
