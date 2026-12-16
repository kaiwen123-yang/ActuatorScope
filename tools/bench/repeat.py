"""AS-P11I. Independent day blocks for offline A/A, A/B and selection diagnostics.

All arrays carry explicit day, block and repeat dimensions. Axis zero of a
trial is never interpreted as an independent day by counting rows or samples.
"""
import argparse
from itertools import product
from pathlib import Path
import numpy as np

from tools.bench.replay import ROOT, check, write_table


TOLERANCE = np.array([.6, .03, .8])  # synthetic mrad, rad/s, degC, not device settings


def rms(y, axis=-1):
    return np.mean(y*y, axis=axis)**.5


def simulate(seed, days, n_load, weak):
    """One simulated instrument. A load, sign and preload form a within-day block."""
    rng = np.random.default_rng(seed)
    groups = np.array(list(product(range(n_load), (-1, 1), (-1, 1))))
    n = len(groups)
    shape = (days, n, 4, 3)  # day, condition, round, slot
    order = np.empty(shape, int)
    for d in range(days):
        for b in range(n):
            start = rng.permutation(3)
            order[d, b] = [np.roll(start, k) for k in (0, 1, 2, int(rng.integers(3)))]
    before = np.empty(shape+(3,))
    before[..., 0] = rng.normal(0, .08, shape)
    before[..., 1] = rng.normal(0, .004, shape)
    before[..., 2] = rng.normal(0, .1, shape)+rng.uniform(21, 42, (days, 1, 1, 1))
    before[..., 0] += (rng.random(shape) < .012)*2  # deliberately misaligned resets
    # Status is logged after the trial. It cannot be used to rematch or choose a replacement.
    complete = rng.random(shape) >= .004
    load, direction, preload = groups.T
    # Prescribed time grid. Perturb only the simulated readout, with shared day and block jitter.
    t = (np.arange(200)+1)*.001
    clock = rng.normal(0, .00012, (days, 1, 1, 1, 1))+rng.normal(0, .00005, shape+(1,))
    gt = 80.*np.sin(t*13)*direction[None, :, None, None, None]
    ref = 80.*np.sin((t+clock)*13)*direction[None, :, None, None, None]
    hidden = (preload*(3+load*.8)+direction)[None, :, None, None, None]
    gain = .005 if weak else 4.
    mean = (hidden + gain*(order[..., None]-1))*np.sin(t*16)
    y = ref + mean + before[..., 0, None]*np.exp(-t/.2)
    y += rng.normal(0, .085, (days, 1, 1, 1, 1))+rng.normal(0, .06, shape+(1,))
    y += .06*np.sin(17*t + rng.normal(size=shape+(1,)))
    # Common coordinates and grid for all three plans, independent of the chosen action.
    return dict(order=order, before=before, complete=complete, q_mrad=np.round(y, 1),
                ref_mrad=gt[0, :, 0, 0], day_id=np.arange(days), block_id=np.arange(n))


def match(before, order, tol):
    """One-to-one preassigned repeats only. Do not use outcomes or post-decision signals."""
    check(before.shape == order.shape+(3,) and order.ndim == 4 and order.shape[-2:] == (4, 3),
          "expected [day, block, 4 rounds, 3 plans]")
    check(np.all(np.sort(order, axis=-1) == np.arange(3)), "unbalanced plans")
    check(np.all(np.isfinite(tol)) and np.all(tol > 0), "invalid reset bounds")
    width = np.ptp(before, axis=(2, 3))
    return np.all(width <= tol, axis=-1), width


def resample(paired, improvement, seed):
    """Resample days. Use the same weights on paired endpoints within each day."""
    n = len(paired)
    if n < 2:
        return [None]*4
    draw = np.random.default_rng(seed).integers(0, n, size=(10000, n))
    gain = improvement[draw].mean(1)
    diff = paired[draw].mean(1)-paired.mean()
    mdd = 2.8*paired.std(ddof=1)/np.sqrt(n)
    # Two-sided size 5% under the centered empirical null, fixed alternative +MDD.
    cutoff = np.quantile(abs(diff), .95)
    power = np.mean(np.abs(diff+mdd) > cutoff) if mdd > 0 else None
    return [mdd, power, *np.quantile(gain, [.025, .975])]


def evaluate(data, tol, name, seed):
    order = data["order"]
    d, n = order.shape[:2]
    check(d >= 2 and len(set(data["day_id"])) == len(data["day_id"]) == d
          and len(set(data["block_id"])) == len(data["block_id"]) == n, "duplicated group")
    matched, width = match(data["before"], order, tol)
    done = data["complete"]
    q = data["q_mrad"]
    goal = data["ref_mrad"]
    check(done.shape == order.shape and done.dtype == np.bool_ and q.shape == order.shape+(200,)
          and np.isfinite(q[done]).all() and goal.shape == (n, 200) and np.isfinite(goal).all(),
          "timing, status or response")
    valid = matched & np.all(done, axis=(2, 3))
    # Restore a canonical plan axis. First two repeats choose. Last two repeats score.
    canonical = np.take_along_axis(q, np.argsort(order, axis=-1)[..., None], axis=3)
    y = canonical[valid]
    day, block = np.nonzero(valid)
    holdout = day >= d//2
    unique = np.unique(day[holdout])
    n_valid = len(day)
    status = dict(scope=name, days=d, blocks=d*n, trials=order.size, aborted_trials=(~done).sum(),
                  reset_matched=matched.sum(), reset_rejected=(~matched).sum(),
                  reset_q_failed=(width[..., 0] > tol[0]).sum(),
                  reset_v_failed=(width[..., 1] > tol[1]).sum(),
                  reset_T_failed=(width[..., 2] > tol[2]).sum(),
                  invalid_pre=(~np.isfinite(width).all(-1)).sum(),
                  incomplete_after_match=(matched & ~valid).sum(), usable_blocks=n_valid,
                  dev_days=d//2, eval_days=d-d//2, paired_days=len(unique),
                  eval_blocks=holdout.sum(), eval_AA_pairs=holdout.sum(), paired_samples_per_trace=200)
    out = dict(fixed_plan=None, median_AA_mrad=None, median_AB_mrad=None, ratio=None,
               mdd_mrad=None, power_at_mdd=None, fixed_rms_mrad=None, selected_rms_mrad=None,
               fixed_minus_selected_mrad=None, lower95_mrad=None, upper95_mrad=None,
               ratio_threshold=None, improvement_threshold=None, hardware_B=None)
    if not unique.size or not np.any(~holdout):
        return dict(**status, **out)
    cost = rms(y-goal[block, None, None, :])
    # No plan or winner is chosen on scoring repetitions. One day has one statistical weight.
    dev = np.stack([cost[day == j, :2].mean((0, 1)) for j in np.unique(day[~holdout])])
    fixed = int(dev.mean(0).argmin())
    decision = cost[:, :2].mean(1).argmin(-1)
    score = cost[:, 2:].mean(1)
    def day_mean(x):
        return np.array([x[day == j].mean() for j in unique])
    common = day_mean(score[:, fixed])
    adaptive = day_mean(score[np.arange(n_valid), decision])
    a1, a2 = y[holdout, 2, 0], y[holdout, 3, 0]
    b = y[holdout, 2:, 1].mean(1)
    aa = np.median(rms(a1-a2))
    ab = np.median(rms((a1+a2)/2-b))
    ratio = aa/ab if ab > 1e-12 else None
    paired = day_mean(cost[:, 2, 0]-cost[:, 3, 0])
    mdd, power, lo, hi = resample(paired, common-adaptive, seed)
    gap = (common-adaptive).mean()
    out.update(fixed_plan=fixed, median_AA_mrad=aa, median_AB_mrad=ab, ratio=ratio,
               mdd_mrad=mdd, power_at_mdd=power, fixed_rms_mrad=common.mean(),
               selected_rms_mrad=adaptive.mean(), fixed_minus_selected_mrad=gap,
               lower95_mrad=lo, upper95_mrad=hi,
               ratio_threshold=int(ratio <= 1/3) if ratio is not None else None,
               improvement_threshold=int(gap >= 5*mdd) if mdd is not None and mdd > 0 else None)
    return dict(**status, **out)


def run(out):
    rows = []
    for d, loads, seed in [(4, 2, 311220), (64, 4, 311221)]:
        # Same noise seeds in both branches. They are paired stress tests, not two independent panels.
        for weak in (False, True):
            batch = simulate(seed, d, loads, weak)
            tag = "synthetic_weak" if weak else "synthetic_resolved"
            row = evaluate(batch, TOLERANCE, tag, 111217)
            check(row["reset_matched"]+row["reset_rejected"] == row["blocks"] and
                  row["usable_blocks"]+row["incomplete_after_match"] == row["reset_matched"],
                  "missing denominator")
            rows.append(row)
            print(tag, d, "days", row["eval_blocks"], "blocks", row["ratio"], row["mdd_mrad"])
    # Deliberately absent contrast and unreliable reset. Neither should produce a passing ratio.
    test = simulate(311220, 4, 2, False)
    none = evaluate(test, TOLERANCE*1e-6, "synthetic_reset_failure", 111217)
    check(none["reset_matched"] == 0 and none["mdd_mrad"] is None, "missing reset")
    test["q_mrad"][:] = 0
    zero = evaluate(test, TOLERANCE, "synthetic_null", 111217)
    check(zero["ratio"] is None and zero["improvement_threshold"] is None, "null denominator")
    write_table(out/"p11_bench_repeat.csv", rows+[none, zero])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--records", type=Path, help="controlled NPZ of prealigned trials, console summary only")
    p.add_argument("--tolerance", type=float, nargs=3, metavar=("MRAD", "RAD_S", "DEG_C"))
    args = p.parse_args()
    if args.records:
        if args.tolerance is None:
            p.error("provide preregistered reset tolerances for recorded data")
        with np.load(args.records, allow_pickle=False) as source:
            print(evaluate(source, np.array(args.tolerance), "recorded_unverified", 111217))
    else:
        run(args.out)
