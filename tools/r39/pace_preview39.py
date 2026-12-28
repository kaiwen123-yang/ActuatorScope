"""Post-protocol diagnostic: actual 50 Hz history versus future velocity peaks.

Cross-load, one gain at a time. Record phases are sensitivity replicates.
Both 'future_' variants are privileged diagnostics, not controllers.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from pace_compare39 import MASSES, GAINS, raw_channels


def packets(d, phase):
    ticks = np.arange(phase, 25000, 20)
    stamp = np.rint(d["time"]*1e9).astype(np.int64)
    ix = np.searchsorted(stamp, ticks*1000000, side="right")-1
    assert np.all(ix >= 0) and np.all(stamp[ix] <= ticks*1000000)
    u, q, v, w = (d[key][ix] for key in ("des_dof_pos", "dof_pos", "dof_vel", "motor_vel"))
    r = np.arange(10, len(ticks)-3)
    gaps = np.arange(6)
    prev = r[:, None]-gaps
    # Current and five prior measurements. No subsequent input in the four causal sets.
    terms = (np.diff(u[r[:, None]-np.arange(7)], axis=1), (u-q)[prev],
             v[prev], w[prev]/5.6)
    design = {
        "joint_now": np.column_stack(((u-q)[r], v[r])),
        "joint": np.column_stack(terms[:3]),
        "motor": np.column_stack((terms[0], terms[-1])),
        "both": np.column_stack(terms),
    }
    tick = ticks[r]
    # Disjoint future targets per cut at 1 ms intervals. No interpolation across the cut.
    future = tick[:, None]+np.arange(1, 41)
    idx = np.searchsorted(stamp, future*1000000, side="right")-1
    valid = ((future*1000000-stamp[idx] < 1000000).all(1)
             & (stamp[idx[:, 0]] > tick*1000000))
    assert valid.any()
    design["future_target"] = np.column_stack(
        (design["both"], d["des_dof_pos"][idx[:, 1::2]]-u[r, None]))
    design["future_ticks"] = np.column_stack(
        (design["both"], d["des_dof_pos"][idx[:, (19, 39)]]-u[r, None]))
    return {k: a[valid] for k, a in design.items()}, d["dof_vel"][idx[valid]], tick[valid]


def ridge(x, y, xnew):
    # Fixed dimensionless penalty; moments use the four other loads only.
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    z = (x-mean)/scale
    base = y.mean(0)
    w = np.linalg.solve(z.T@z+len(x)*.001*np.eye(x.shape[1]), z.T@(y-base))
    return (xnew-mean)/scale@w+base


def evaluate(data):
    for gain in GAINS:
        for phase in range(20):
            jobs = {m: packets(data[m][gain], phase) for m in MASSES}
            for hold in MASSES:
                train = [jobs[m] for m in MASSES if m != hold]
                choices, target, tick = jobs[hold]
                y = np.vstack([r[1] for r in train])
                for name, x in choices.items():
                    other = np.vstack([r[0][name] for r in train])
                    for lead in (0, 20):
                        # The privileged case gets no commands beyond the end of this window.
                        trim = -10 if name == "future_target" and lead == 0 else None
                        if name == "future_ticks" and lead == 0:
                            trim = -1
                        pred = ridge(other[:, :trim], y, x[:, :trim])
                        s = slice(lead, lead+20)
                        truth = np.max(abs(target[:, s]), 1)
                        estimate = np.max(abs(pred[:, s]), 1)
                        excess = estimate-truth
                        late = tick >= 20000
                        yield dict(load=hold, pd=gain, phase=phase, input=name,
                                   lead_ms=lead, dropped=1237-len(tick), n=len(tick), n_late=int(late.sum()),
                                   v_rmse=np.sqrt(np.mean((pred[:, s]-target[:, s])**2)),
                                   peak_mae=np.mean(abs(excess)),
                                   late_peak_mae=np.mean(abs(excess[late])),
                                   peak_bias=np.mean(excess), late_peak_bias=np.mean(excess[late]),
                                   peak_under95=np.percentile(np.maximum(-excess[late], 0), 95))


def run(folder, dest):
    data = raw_channels(folder)
    rows = list(evaluate(data))
    assert len(rows) == 15*20*6*2
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"pace_causal.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "history-only rows and privileged diagnostics")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    run(args.input, args.output)
