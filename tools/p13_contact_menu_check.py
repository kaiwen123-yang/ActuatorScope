"""Public AS-P13HM audit: root allocation, original tolerances and primary gate arithmetic."""
import argparse
import hashlib
import json

import numpy as np

from p13_contact_check import TABLES, close, read, verify


def check_config():
    freeze = json.loads((TABLES/"p13_contact_menu_lock.json").read_text())
    old = json.loads((TABLES/"p13_contact_lock.json").read_text())
    verify(freeze["menu"] == [0., -.4, -.2, .15, .35, .6, .95], "modified gain menu")
    verify((freeze["repeat_root"], freeze["repeat_n"]) == (13121652, 4096), "replication size")
    for key, expected in freeze["outputs"].items():
        path = TABLES/f"p13_contact_menu_dev_{key}.csv"
        verify(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, "dev hash")
    for key, value in freeze["AA95_mrad"].items():
        verify(value == old["AA95_mrad"][key], "recalibrated tolerance")
    return freeze


def audit(fold, locked, shares=None):
    n = locked["n"] if fold == "dev" else locked["repeat_n"]
    parent = read("menu_"+fold, "parents")
    gate = read("menu_"+fold, "gate")
    clock = read("menu_"+fold, "clock")
    verify(len(gate) == 64 and len(clock) == 40, "missing result")
    verify(sorted(int(r["parent"]) for r in parent) == list(range(n)), "parent counts")
    for k in range(1, 5):
        group = [r for r in parent if int(r["task"]) == k]
        verify(len(group) == n//4 and all(int(r["pairs"]) == 4 and
               int(r["parent"]) % 4 == k-1 for r in group), "mismatched task")
        def get(key):
            return np.array([float(row[key]) for row in group])
        mdd = 2.8*get("mean_AA_mrad").std(ddof=1)/np.sqrt(len(group))
        regret = np.stack([get(f"fixed_{j}_mrad") for j in range(7)], axis=1)
        h = regret.mean(0).min()
        loo = ((regret.sum(0)-regret)/(len(group)-1)).min(1)
        if shares:
            assigned = [r for r in shares if r["fold"] == fold and int(r["task"]) == k]
            verify(sorted(int(r["parent"]) for r in assigned) == sorted(int(r["parent"]) for r in group),
                   "winner parent IDs")
        for r in clock:
            if int(r["task"]) != k:
                continue
            key = r["clock"]+"_"+r["ties"]
            close(get(key).sum(), r["matched"])
            close(get(key+"_diff").sum(), r["different"])
            close((get(key) > 0).sum(), r["support_parents"])
            verify(int(r["pairs"]) == n, "clock denominator")
        for row in gate:
            if int(row["task"]) != k or row["firmware"] != "all":
                continue
            stage, rule = row["stage"], row["ties"]
            close(h, row["H_mrad"])
            close(mdd, row["MDD_mrad"])
            if rule == "tolerance":
                close(locked["AA95_mrad"][f"free_native_{k}"], row["tie_mrad"])
            v0 = get(stage+"_G0_mrad")
            v1 = get(stage+"_G1_mrad")
            close(v0.mean(), row["G0_mrad"])
            close(v1.mean(), row["G1_mrad"])
            gap = (v1-v0).mean()-.2*h
            close(gap, row["A3_margin_mrad"])
            gap_loo = ((v1-v0).sum()-(v1-v0))/(len(group)-1)-.2*loo
            close(gap_loo.min(), row["loo_min_A3"])
            close(gap_loo.max(), row["loo_max_A3"])
            partition = [float(row[k+"_A3_contribution_mrad"]) for k in ("common", "unmatched", "conflict")]
            close(sum(partition), (v1-v0).mean())
            for name, v in (("G0", v0), ("G1", v1)):
                close(v.max(), row[name+"_worst_parent_mrad"])
                close(np.sort(v)[-int(np.ceil(len(group)*.01)):].mean(), row[name+"_top_1pct_mrad"])
            rates = np.array([float(row[f"opt_{j}"]) for j in range(7)])
            if shares:
                code = "strict" if rule == "strict" else "tolerance420"
                count = np.array([[int(record[f"{code}_{j}"]) for j in range(7)] for record in assigned])
                per_parent = 8 if rule == "strict" else 8*420
                verify((count.sum(1) == per_parent).all(), "incomplete winner count")
                np.testing.assert_allclose(count.mean(0)/per_parent, rates, atol=1e-9, rtol=0)
                omit_top = ((count.sum(0)-count)/(per_parent*(len(group)-1))).max(1)
                close(omit_top.max(), row["loo_max_share"])
            close(rates.sum(), 1.)
            close(rates.max(), row["max_share"])
            count = get(stage+"_"+rule)
            hits = get(stage+"_"+rule+"_diff")
            close(count.sum(), row["matched"])
            close(hits.sum(), row["different"])
            if np.count_nonzero(count) > 1:
                omit = (hits.sum()-hits)/(count.sum()-count)
                close(omit.min(), row["loo_min_A4"])
                close(omit.max(), row["loo_max_A4"])
            passed = (rates.max() <= .5 and h >= 10*mdd > 0 and gap >= 0 and
                      count.sum() > 0 and hits.sum()/count.sum() >= .1)
            verify(passed == (row["joint"] == "pass"), "gate changed")
    print("PASS", fold, n, "parents, 64 gate rows, 40 timing summaries")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev-only", action="store_true")
    dev_only = p.parse_args().dev_only
    cfg = check_config()
    shares = None if dev_only else read("menu", "shares")
    audit("dev", cfg, shares)
    if not dev_only:
        verify(len(shares) == 4608, "winner table")
        audit("repeat", cfg, shares)
