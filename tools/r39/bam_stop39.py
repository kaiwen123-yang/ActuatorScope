"""Post hoc diagnostic: does the symmetric stop rule prefer a false mass?

The implied mass uses BOTH outcomes and must never feed a prediction.
The separate static-friction fraction check uses labeled mass as an oracle.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from bam_compare39 import unpack, sample, make_prefix, predict, G, Q0, KT, R, BETA, FC


def normalized_residual(x, mass, gain, length, rod):
    # Zero-speed budget of published XL-330 M6, including load dependence.
    mt = gain*(.75-x)
    gt = -(mass+.5*rod)*G*length*np.sin(x+Q0)
    f = FC+.0008513719673776765
    f += abs(.10651211228971481*gt-.22781736172050673*mt)
    f += abs(.14201808120858034*gt-1.4725366831870136e-8*mt)
    if gt*mt < 0 and abs(mt) != abs(gt):
        f += .00298581585293041*gt**2 if abs(gt)<abs(mt) else .00526632315329998*mt**2
    return (mt+gt)/f


def check(folder):
    data = unpack(folder)
    for (m, length, kp), name in sorted(data):
        if name != "steps":
            continue
        info, step = data[(m, length, kp), name]
        _, rod, _, vin = info
        gain = KT/R*vin*BETA*kp
        t = step[:, 0]
        j = np.flatnonzero(np.diff(step[:, 1]))+1
        q2 = np.median(step[(t >= t[j[3]-1]-.15) & (t < t[j[3]]), 2])
        values = []
        for h in range(20):
            clock, x = sample(step, h)
            _, q1, _ = make_prefix(info, clock, x, t[j[:3]])
            ratio = lambda q: normalized_residual(q, m, gain, length, rod)
            old = ratio(q1)
            pred = brentq(lambda q: ratio(q)+np.clip(old, -1, 1), -1.5, 1.5)
            assert abs(ratio(pred)+np.clip(old, -1, 1)) < 1e-8
            eq, symmetric, _ = predict(info, m, q1)
            # Outcome-dependent quantity for explaining cancellation only.
            apparent = gain*(1.5-q1-q2)/(G*length*(np.sin(q1+Q0)+np.sin(q2+Q0))) - rod/2
            values.append([apparent*1000, (apparent-m)*1000, (eq-q2)*1000,
                           abs(symmetric-q2)*1000, abs(pred-q2)*1000, abs(old)>1])
        yield [round(m*1000), round(length*100), kp, *np.median(values, 0)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    rows = list(check(args.input))
    assert len(rows) == 60
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output/"bam_stop.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("mass_g arm_cm kp implied_mass_g bias_g eq_signed_mrad symmetric_abs_mrad normalized_abs_mrad first_outside".split())
        writer.writerows(rows)
    a = np.array(rows)
    print(len(a), "bias negative", sum(a[:,4]<0), "medians", np.median(a[:,4:],0))
    print("improved", sum(a[:,7]<a[:,6]), "bias by gain", [np.median(a[a[:,2]==i,4]) for i in np.unique(a[:,2])])
