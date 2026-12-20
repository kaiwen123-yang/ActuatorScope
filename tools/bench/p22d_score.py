"""Read the exported three-run CSVs. Unit: one recording on one bench."""
import argparse
from pathlib import Path
import csv
from collections import Counter
from statistics import mean, median

from tools.bench.p22_dynamics import require, write


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def score(folder, dest):
    trials = read(folder/"trials.csv")
    legs = read(folder/"legs.csv")
    snap = read(folder/"cutoffs_200ms.csv")
    totals = []
    timing = []
    for j in ["1", "2", "3"]:
        group = [r for r in trials if r["run"] == j]
        require(len(group) == 28 and all(r["completed"] == "True" for r in group), "missing trials")
        table = [r for r in legs if r["run"] == j]
        require(len(table) == 36, "missing legs")
        sweep = next(r for r in group if r["group"] == "sweep")
        fixed = next(r for r in group if r["group"] == "paired")
        varied = next(r for r in group if r["group"] == "amplitude")
        subset = [r for r in table if r["group"] == "paired"]
        raw = mean(abs(float(r["measured_change_deg"])-float(r["integral_deg"])) for r in subset)
        half = mean(abs(float(r["measured_change_deg"])-float(r["half_bin_sensitivity_deg"])) for r in subset)
        totals.append(dict(run=j, windows=len(group), sent=sum(int(r["targets"]) for r in group),
                           active_rx=sum(int(r["n_rx"]) for r in group),
                           sweep_ms=sweep["duration_ms"], sweep_start_deg=sweep["start_deg"],
                           sweep_end_deg=sweep["before_disable_deg"], sweep_integral_deg=sweep["erpm_integral_deg"],
                           sweep_internal_zeros=sweep["interior_zero_speed"], fixed_ms=fixed["duration_ms"],
                           varied_ms=varied["duration_ms"], fixed_mae_deg=raw, fixed_half_bin_mae_deg=half,
                           peak_abs_erpm=max(abs(int(r[k])) for r in group for k in ["min_erpm","max_erpm"]),
                           peak_abs_iq_A=max(abs(float(r[k])) for r in group for k in ["min_iq_A","max_iq_A"]),
                           max_temp=max(int(r["max_board_degC"]) for r in group)))
        for kind, label, bins in [("paired", "setting_erpm", ["40","50","70"]),
                                  ("amplitude", "nominal_span_deg", ["3.0","4.5","6.0"])]:
            for val in bins:
                for direction in ("positive", "negative"):
                    x = [r for r in table if r["group"] == kind and r[label] == val
                         and r["direction"] == direction]
                    require(len(x) == (4 if kind == "paired" else 2), "unbalanced design")
                    hit = [float(r["first_crossing_ms"]) for r in x if r["first_crossing_ms"]]
                    timing.append(dict(run=j, kind=kind, direction=direction, setting_erpm=x[0]["setting_erpm"],
                                       nominal_span_deg=x[0]["nominal_span_deg"], n=len(x), crossings=len(hit),
                                       median_crossing_ms=median(hit) if hit else None))
    require(len(snap) == 72, "short runs")
    for v in (40,50,70):
        short = [r for r in snap if r["group"] == "out" and int(r["setting_erpm"]) == v]
        require(len(short) == 12, "short settings")
        print("200 ms", v, Counter((r["n"], r["position_deg"], r["speed_erpm"]) for r in short))
    print("integral discrepancy", mean(r["fixed_mae_deg"] for r in totals), mean(r["fixed_half_bin_mae_deg"] for r in totals))
    dest.mkdir(exist_ok=True, parents=True)
    write(dest/"p22d_rounds.csv", totals)
    write(dest/"p22d_timing.csv", timing)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    score(args.data, args.destination)
