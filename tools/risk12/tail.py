"""Post-hoc influence audit. No retraining, threshold change or exclusion from the panel."""
import argparse
import sys
from pathlib import Path

import numpy as np

from .core import (PROPOSALS, RULES, accept, digest, json_read, pick, require, rms)
from .repeat import q_batch
from .score import PREFIX, TABLES, aggregate, save
from .audit import RECEIPT, STATS, compare


def influence(z, split, policy):
    c, fb, V = [z[split+"_"+k] for k in ("cost", "G0", "V")]
    gray = pick(c, fb)-c.min(1)
    n = len(c)//8
    offset = 0 if split == "Q" else 512
    for name in ("G0", *PROPOSALS):
        for rule in (("raw",) if name == "G0" else RULES):
            if name == "G0":
                a = fb
            else:
                candidate = z[split+"_"+name]
                accepted = accept(rule, candidate, fb, V, policy["high"], policy["thresholds"][name])
                a = np.where(accepted, candidate[:, 0].astype(int), fb)
            e = pick(c, a)-c.min(1)
            i = e.argmax()
            mean = aggregate(e)
            effect = aggregate(e-gray)
            leave_one = (effect.sum()-effect)/(n-1)
            k = int(np.ceil(.01*len(c)))
            j = int(np.ceil(.05*len(c)))
            ordered = np.sort(e)
            yield dict(split=split, proposal=name, rule=rule, parents=n,
                       worst_parent=offset+i//8, worst_history=i%8, selected=a[i],
                       best=c[i].argmin(), V_mrad=V[i], worst_mrad=e[i],
                       worst_share=e[i]/e.sum(), tail1_n=k, tail1_mrad=ordered[-k:].mean(),
                       tail5_n=j, tail5_mrad=ordered[-j:].mean(), all_regret_mrad=e.mean(),
                       without_worst_parent_mrad=(mean.sum()-mean[i//8])/(n-1),
                       vs_G0_mrad=effect.mean(), min_leave1_vs_G0=leave_one.min(),
                       min_parent_removed=offset+leave_one.argmin(), max_leave1_vs_G0=leave_one.max(),
                       max_parent_removed=offset+leave_one.argmax())


def replay(code, scratch, z, provenance):
    for name, h in provenance["Q"]["source"].items():
        require(digest(code/name) == h, "wrong simulator version")
    sys.path.insert(0, str(code))
    import p11_family as fam
    import p11_physics as phy
    fam.WORK = scratch / "servo"
    c, fb = z["Q_cost"], z["Q_G0"]
    i = (pick(c, fb)-c.min(1)).argmax()
    pid, h = divmod(int(i), 8)
    d = q_batch(fam, np.array([pid]))
    ix = slice(h, h+1)
    rx, plan, gain, param, cut, ref = [d[k][ix] for k in ("rx", "plan", "gain", "params", "cut", "ref")]
    y, _, trace = fam.simulate(cut, param, plan, gain, trace=True)
    np.testing.assert_array_equal(y, d["labels"][ix])
    np.testing.assert_array_equal(rms(1000*y - 1000*ref[:, None])[0], c[i])
    p = phy.select(rx, "known", 8)
    p[0] = phy.refine(rx, p[:1])[0]
    s, _, r = phy.history(np.repeat(rx, 8, 0), p)
    forecast, _, _ = fam.simulate(s, p, np.repeat(plan, 8, 0), np.repeat(gain, 8, 0))
    scores = phy.norm(r).astype("f").astype(float)
    w = 1/(1+10*scores)
    w /= w.sum()
    forecast_cost = rms(1000*forecast.astype("f").astype(float)-1000*ref[:, None])
    expected = w @ forecast_cost
    require(forecast_cost[0].argmin() == fb[i] and expected.argmin() == z["Q_cost8"][i, 0],
            "different replay action")
    for j in range(7):
        r = trace[0, j]
        yield dict(parent=pid, history=h, task=1+pid%4, action=j, gain=gain[0, j],
                   true_cost_mrad=c[i, j], G0_cost_mrad=forecast_cost[0, j],
                   cost8_mrad=expected[j], best_world_cost_mrad=forecast_cost[:, j].min(),
                   worst_world_cost_mrad=forecast_cost[:, j].max(),
                   worlds_preferring=int((forecast_cost.argmin(1)==j).sum()),
                   limit_ticks=int((np.abs(r[:, 3]) > r[:, 4]).sum()),
                   peak_load_error_mrad=1000*np.abs(y[0, j]-ref[0]).max(),
                   true_servo=int(param[0, 8]), G0_servo=int(p[0, 8]),
                   true_delay_ms=int(param[0, 7]), G0_delay_ms=int(p[0, 7]),
                   true_bw_Hz=param[0, 5], G0_bw_Hz=p[0, 5], true_ramp=param[0, 12],
                   G0_ramp=p[0, 12])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tools", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    root = args.out or TABLES
    receipt = json_read(root/RECEIPT)
    require(receipt["summary_sha256"] == digest(root/STATS), "digest mismatch")
    with np.load(root/STATS, allow_pickle=False) as z:
        arrays = dict(z)
    rows = [r for k in ("validation", "Q") for r in influence(arrays, k, receipt["policy"])]
    path = root/(PREFIX+"influence.csv")
    extreme = root/(PREFIX+"extreme.csv")
    if args.tools and args.work and args.out:
        save(path, rows)
        save(extreme, list(replay(args.tools, args.work, arrays, receipt)))
    compare(path, rows)
    import csv
    with extreme.open(encoding="utf-8", newline="") as f:
        for j, r in enumerate(csv.DictReader(f)):
            i = int(r["parent"])*8+int(r["history"])
            require(int(r["action"]) == j and np.isclose(float(r["true_cost_mrad"]),
                                                        arrays["Q_cost"][i, j], atol=1.e-8), "case mismatch")
    require(j == 6, "incomplete diagnostic")
    print("PASS 100 tail summaries and seven actions")
