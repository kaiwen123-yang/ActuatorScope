"""A necessary restriction of the two-inertia interpretation, not a causal inverse.

For fixed sensors and fixed shaft K,C, inverse transfer p/q is affine in
attached inertia at each frequency. Compare a shared relative filter to
this larger class on held-out files. The 120 inertia permutations are
controls for label specificity, not 120 independent runs.
"""
import argparse
import csv
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from pace_compare39 import F, MASSES, folds, inertia, load_data


def estimate(stats, u):
    p, c = stats[:, 0].real, stats[:, 1]
    z = u[:, None]
    center = (p*z).sum(0)/p.sum(0)
    offset = z-center
    slope = (c*offset).sum(0)/(p*offset**2).sum(0)
    common = c.sum(0)/p.sum(0)
    return common, slope, center


def compare(data):
    ix = np.flatnonzero((F >= .4) & (F <= 100))
    low = F[ix] < 25.
    norm = lambda v: np.linalg.norm(v)
    stats = {}
    for k, a in data.items():
        x, y = a[:2, ix]
        raw = np.stack([abs(y)**2, np.conj(y)*x]) / norm(x)**2
        stats[k] = gaussian_filter1d(raw, 12.5, axis=1)
    mass = np.array([inertia(k) for k in MASSES])
    for split, label, train, test in folds():
        moments = np.stack([stats[k] for k in train])
        for idx, perm in enumerate(permutations(range(5))):
            val = dict(zip(MASSES, mass[list(perm)]))
            a, b, center = estimate(moments, np.array([val[m] for m, _ in train]))
            for load, pd in test:
                x, y = data[load, pd][:2, ix]
                d0 = x-a*y
                d1 = x-(a+(val[load]-center)*b)*y
                yield dict(split=split, hold=label, load=load, pd=pd, perm=idx,
                           assigned="".join(str(i) for i in perm),
                           common=norm(d0)/norm(x), load_linear=norm(d1)/norm(x),
                           common_low=norm(d0[low])/norm(x[low]),
                           load_linear_low=norm(d1[low])/norm(x[low]))


def run(folder, dest):
    rows = list(compare(load_data(folder)))
    assert len(rows) == 2*120*15
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"pace_inverse.csv").open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for split in ("load", "gain"):
        for suffix in ("", "_low"):
            x = np.array([[r["common"+suffix], r["load_linear"+suffix]]
                          for r in rows if r["split"] == split])
            labels = np.array([r["perm"] for r in rows if r["split"] == split])
            means = np.stack([x[labels == i].mean(0) for i in range(120)])
            print(split, suffix, means[0], "lower control errors",
                  np.sum(means[1:, 1] < means[0, 1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    run(args.input, args.output)
