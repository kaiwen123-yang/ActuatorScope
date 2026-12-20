"""Apply frozen P22/P24 signed-speed diagnostics to P23 windows without refitting."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from tools.bench.p22_dynamics import require, write


def integrated(t_ns, v):
    return np.sum(np.diff(t_ns)*(v[1:]+v[:-1]))*.5e-9/14


def evaluate(sources, published):
    with published.open(encoding="utf8") as stream:
        offsets = {float(r["fit_erpm"]) for r in csv.DictReader(stream)}
    require(offsets == {5.460179548}, "P24B baseline changed")
    b = offsets.pop()
    windows = defaultdict(list)
    for path in sources:
        with path.open(encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                if row["phase"] == "response":
                    windows[row["kind"],row["repetition"]].append(row)
    results = []
    for (kind, repeat), rows in windows.items():
        t = np.array([int(r["stamp_ns"]) for r in rows])
        v = np.array([int(r["speed_erpm"]) for r in rows])
        q = np.array([float(r["unwrapped_deg"]) for r in rows])
        require(np.all((np.diff(t) > 0) & (np.diff(t) < 35000000)), "timing")
        observed = q[-1]-q[0]
        record = dict(kind=kind, repetition=repeat, n=len(rows),
                      change_deg=observed, absolute_counts_deg=sum(abs(np.diff(q))))
        for name, delta in (("raw",0.), ("half_bin",5.), ("p24",b)):
            estimate = integrated(t, v+np.sign(v)*delta)
            record[name+"_deg"] = estimate
            record[name+"_abs_error_deg"] = abs(estimate-observed)
        results.append(record)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path, nargs="+")
    p.add_argument("--p24", type=Path, default=Path("results/p24_integral.csv"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write(args.out, evaluate(args.events, args.p24))
