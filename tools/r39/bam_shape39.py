"""Post-baseline diagnostic of a load-dependent sliding law under the B11 masks.

Fixed constants from publicly documented Rhoban/bam XL330 m6 parameters
(a3d02daa). This integrates observed velocity; it is not a firmware replica.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pathlib import Path
from bam_compare39 import ( unpack, one_history, predict, FC, BV)

# Candidate masses in kilograms, not the discrete values in the evaluation data.
BROAD = np.linspace(0., .5, 101)


def grid_balance(block, rod, grid):
    z, drive, lever, speed, dt = block
    w = dt/(2*dt.sum(axis=1, keepdims=True))
    # Composite trapezoid weights for native times, one row per window.
    weights = np.pad(w, ((0, 0), (0, 1))) + np.pad(w, ((0, 0), (1, 0)))
    gravity = -(grid[:, None, None]+rod/2)*lever
    s = np.exp(-np.abs(speed/.2606668812858925)**8.528815753151498)
    base = FC + .0008513719673776765*s
    linear = abs(.10651211228971481*gravity - .22781736172050673*drive)
    extra = abs(.14201808120858034*gravity - 1.4725366831870136e-8*drive)
    quadratic = np.where(abs(gravity)<abs(drive), .00298581585293041*gravity**2,
                         .00526632315329998*drive**2)
    quadratic *= (drive*gravity<0) & (abs(gravity)!=abs(drive))
    dynamic = base+linear+s*(extra+quadratic)
    friction = dynamic*np.sign(speed)+BV*speed
    a = (friction*weights).sum(2)
    b = z[:, 3]-grid[:, None]*z[:, 0]
    return np.column_stack([np.sum(a*a, axis=1), np.sum(a*b, axis=1), np.sum(b*b, axis=1)])


def profile(stats, fixed=False):
    aa, ab, bb = stats.T
    scale = np.ones_like(aa) if fixed else np.maximum(0., ab/np.maximum(aa, 1.e-20))
    return np.maximum(bb+scale*(scale*aa-2*ab), 0.), scale


def equal_blocks(p, s):
    # Offline sensitivity only. Never treated as an available active policy.
    pos = np.flatnonzero(s[0][:, 1] > 0)
    neg = np.flatnonzero(s[0][:, 1] < 0)
    n = (min(len(p[0]), len(pos), len(neg))//2)*2
    assert n >= 4
    take = lambda ix, k: ix[np.linspace(0, len(ix)-1, k, dtype=int)]
    subset = lambda data, ix: tuple(a[ix] for a in data)
    yield "equal_pre", subset(p, take(np.arange(len(p[0])), n))
    yield "sine_pos", subset(s, take(pos, n))
    yield "sine_neg", subset(s, take(neg, n))
    yield "sine_balanced", subset(s, np.r_[take(pos, n//2), take(neg, n//2)])


def settings(pre, sine, rod, compare_count=False):
    # Paired optional calibration and main prefix stay separate until pooling.
    a = grid_balance(pre, rod, BROAD)
    b = grid_balance(sine, rod, BROAD)
    cases = [("pre", a, [pre]), ("sine", b, [sine]), ("both", a+b, [pre, sine])]
    if compare_count:
        cases.extend((name, grid_balance(block, rod, BROAD), [block])
                     for name, block in equal_blocks(pre, sine))
    for tag, coarse, blocks in cases:
        n = sum(len(block[0]) for block in blocks)
        assert n >= 3
        for fixed in (False, True):
            scores, _ = profile(coarse, fixed)
            center = BROAD[np.argmin(scores)]
            fine = np.arange(max(0, round(center*10000)-50),
                             min(5000, round(center*10000)+50)+1)/10000
            stats = sum(grid_balance(block, rod, fine) for block in blocks)
            e, scale = profile(stats, fixed)
            j = int(np.argmin(e))
            aa = stats[j, 0]
            yield tag, fixed, n, fine[j], scale[j], np.sqrt(e[j]/n), aa


def batch(job):
    key, info, step, sine = job
    t, u = step[:, 0], step[:, 1]
    switches = 1+np.flatnonzero(np.diff(u))
    assert list(u[switches]) == [.75, 1.55, .75, 0.]
    truth = np.median(step[(t >= t[switches[3]-1]-.15) & (t < t[switches[3]]), 2])
    out = []
    for width, channel in ((3, "position"), (1, "position"), (3, "pwm")):
        samples = {}
        for phase in range(20):
            q1, _, p, s, fut = one_history(
                info, step, sine, phase, t[switches[:3]], width, channel, with_intervals=True)
            n_fut = len(fut[0])
            assert n_fut
            for tag, fixed, n, mass, scale, fit, aa in settings(
                    p, s, info[1], width == 3 and channel == "position"):
                eq, h, _ = predict(info, mass, q1)
                a, b, c = grid_balance(fut, info[1], np.array([mass]))[0]
                suffix = np.sqrt(max(c+scale*(scale*a-2*b), 0.)/n_fut)
                assert np.isfinite([eq, h, fit, suffix, scale]).all() and aa>0
                samples.setdefault((tag, fixed), []).append(
                    [n, mass*1000, abs(mass-key[0])*1000, scale, fit*1000, suffix*1000,
                     abs(eq-truth)*1000, abs(h-truth)*1000, (eq-q1)*(truth-q1)>0,
                     mass == 0 or mass == .5, scale == 0])
        for (tag, fixed), rows in samples.items():
            assert len(rows) == 20
            a = np.asarray(rows)
            keys = ("observations", "mass_fit_g", "mass_abs_g", "scale",
                    "fit_mNm", "suffix_mNm", "static_abs_mrad", "history_abs_mrad")
            out.append(dict(mass_g=round(1000*key[0]), arm_cm=round(key[1]*100), gain=key[2],
                            intervals=width, channel=channel, source=tag,
                            method="shape_fixed" if fixed else "shape_joint",
                            **dict(zip(keys, np.median(a[:, :8], axis=0))),
                            mass_span_g=np.ptp(a[:, 1]), scale_span=np.ptp(a[:, 3]),
                            shift_correct=a[:, 8].mean(), mass_bound=int(a[:, 9].sum()),
                            scale_zero=int(a[:, 10].sum())))
    return out


def run(folder, output, workers):
    ds = unpack(folder)
    jobs = []
    for key, traj in sorted(ds):
        if traj == "steps":
            info, step = ds[key, traj]
            other, sine = ds[key, "sin_sin"]
            assert info == other
            jobs.append((key, info, step, sine))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for result in pool.map(batch, jobs) for r in result]
    assert len(rows) == 1560
    output.mkdir(exist_ok=True, parents=True)
    with (output/"bam_shape.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("file-conditions", len(rows), "mass boundary phases", sum(r["mass_bound"] for r in rows))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("input", type=Path)
    arg.add_argument("output", type=Path)
    arg.add_argument("--workers", type=int, default=4)
    args = arg.parse_args()
    assert __debug__ and 1<=args.workers<=8
    run(args.input, args.output, args.workers)
