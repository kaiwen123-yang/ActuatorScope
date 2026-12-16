"""Reaggregate AS-P13H public tables. No JAX, simulator cache, GPU or hardware needed."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[1]/"results"


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def read(fold, name):
    with (TABLES/f"p13_contact_{fold}_{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), atol=5e-8, rtol=1e-8)


def audit(fold, start, stop, lock):
    parents = read(fold, "parents")
    gates = read(fold, "gate")
    control = read(fold, "controls")
    cases = ("free_native",) if fold == "precision" else (
        "held_native", "free_native", "held_lowpass", "free_lowpass")
    verify(len(parents) == len(cases)*(stop-start), "parent rows")
    verify(len(control) == len(cases)*4*len(lock["methods"]), "estimator rows")
    verify(len(gates) == (64 if fold == "precision" else 128), "gate rows")
    for case in cases:
        panel = [r for r in parents if r["case"] == case]
        verify(sorted(int(p["parent"]) for p in panel) == list(range(start, stop)), "parent IDs")
        for task in range(1, 5):
            group = [p for p in panel if int(p["task"]) == task]
            n = len(group)
            verify(n*4 == stop-start and all(int(p["parent"]) % 4 == task-1
                   and int(p["attempts"]) == 4 for p in group), "parent sampling")
            def values(name):
                return np.array([float(r[name]) for r in group])
            verify(values("direction").sum() == 0, "direction balance")
            h = min(values(f"fixed_{k}_mrad").mean() for k in range(7))
            mdd = 2.8*values("mean_AA_mrad").std(ddof=1)/np.sqrt(n)
            for r in control:
                if r["case"] != case or int(r["task"]) != task:
                    continue
                own, ref = (values(r[key]+"_mrad") for key in ("method", "reference"))
                close(own.mean(), r["regret_mrad"])
                close((own-ref).mean(), r["diff_mrad"])
                close(np.sort(own)[-int(np.ceil(n/100)):].mean(), r["top_1pct_mrad"])
            for r in gates:
                if r["case"] != case or int(r["task"]) != task or r["firmware"] != "all":
                    continue
                independent = r.get("stage") == "noise"
                strict = r["ties"] == "strict"
                matched = values(("noise_strict" if strict else "noise_tol") if independent else
                                 ("strict" if strict else "tolerance"))
                verify(int(r["parents"]) == n and int(r["matched"]) == matched.sum()
                       and int(r["matched_parents"]) == np.count_nonzero(matched)
                       and int(r["unmatched"]) == 4*n-matched.sum(), "match denominator")
                if not independent or not strict:
                    events = values("noise_tied_diff" if independent else ("strict_diff" if strict else "tol_diff"))
                    verify(events.sum() == int(r["different"]), "changes")
                if matched.sum():
                    close(int(r["different"])/matched.sum(), r["A4_rate"])
                else:
                    verify(r["A4"] == r["A4_rate"] == "NA", "missing matches")
                close(h, r["H_mrad"])
                close(mdd, r["MDD_mrad"])
                prefix = "noise_" if independent else ""
                g0 = values(prefix+"G0" if independent else "G0_mrad").mean()
                g1 = values(prefix+"G1" if independent else "G1_mrad").mean()
                close(g1-g0-.2*h, r["A3_margin_mrad"])
                share = [float(r[f"opt_{j}"]) for j in range(7)]
                close(sum(share), 1.)
                close(max(share), r["max_share"])
                if not strict and fold != "pilot":
                    close(lock["AA95_mrad"][case+"_"+str(task)], r["tie_mrad"])
                ok = (max(share) <= .5 and h >= 10*mdd and mdd > 0 and h > 0
                      and g1-g0 >= .2*h and matched.sum() and int(r["different"]) >= .1*matched.sum())
                verify(bool(ok) == (r["joint"] == "pass"), "joint screen")
    return len(parents)


if __name__ == "__main__":
    snapshot = json.loads((TABLES/"p13_contact_lock.json").read_text())
    for name, expected in snapshot["outputs"].items():
        raw = (TABLES/f"p13_contact_dev_{name}.csv").read_bytes().replace(b"\r\n", b"\n")
        verify(hashlib.sha256(raw).hexdigest() == expected, "development lock")
    total = sum(audit(*args, snapshot) for args in [("pilot", 0, 32), ("dev", 0, 512),
                ("repeat", 512, 1024), ("precision", 0, 2048)])
    for task in range(1, 5):
        rows = [r for r in read("precision", "causes") if int(r["task"]) == task and r["ties"] == "strict"]
        verify(len(rows) == 7 and sum(int(r["attempts"]) for r in rows) == 2048, "cause partition")
        g = [r for r in read("precision", "fresh") if int(r["task"]) == task]
        verify(len(g) == 24 and all(int(r["attempts"]) == 2048 for r in g), "clock partition")
    print("PASS AS-P13H, AS-P13HR and AS-P13HP:", total, "parent-condition rows, fixed thresholds.")
