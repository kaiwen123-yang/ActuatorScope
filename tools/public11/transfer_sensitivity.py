"""Post-hoc guard against capacity and penalty confounding in AS-P11PT."""
import argparse
from pathlib import Path

import numpy as np

from .records import require
from .transfer import PANELS, SEEDS, read, verified
from .transfer_score import design, folds, write, PREFIX


def family(x, y, z, reference_df=None):
    """Solve the full ridge path from a training-only Gram eigendecomposition."""
    mu, sigma = x.mean(0), x.std(0)
    sigma[sigma < 1e-9] = 1
    a, b = (x-mu)/sigma, (z-mu)/sigma
    eig, v = np.linalg.eigh(a.T@a / len(x))
    eig = np.maximum(eig, 0.)
    bias = y.mean(0)
    left, right = b@v, (v.T@(a.T@(y-bias)))/len(x)

    def df(lam):
        return (eig/(eig+lam)).sum()

    target = df(.001) if reference_df is None else reference_df
    lo, hi = 1.e-14, 1.e8
    require(df(lo) >= target >= df(hi), "degrees of freedom out of reach")
    for _ in range(80):
        mid = np.sqrt(lo*hi)
        if df(mid) > target:
            lo = mid
        else:
            hi = mid
    require(abs(df(mid)-target) < 1e-8, "df mismatch")
    for label, penalty in (("low", .0001), ("default", .001), ("high", .01), ("match_diff", mid)):
        yield label, penalty, df(penalty), (left/(eig+penalty))@right+bias


def compute(name, work):
    folder = work / name
    m = read(folder/"input.done")
    require(verified(folder, m), "stale labels")
    y = np.load(folder/"y.npy", allow_pickle=False)
    diff = design(np.load(folder/"rx.npy", mmap_mode="r", allow_pickle=False))[0]
    cases = [("diff", 0)] + [(model, seed) for model in (
        "fork-best", "fork-random", "transformer-best", "gru-best") for seed in SEEDS]
    for split, roles, fit, val in folds(name, m):
        lengths = [m["ids"][r][1]-m["ids"][r][0] for r in roles["evaluate"]]
        ends = np.cumsum(lengths)[:-1]
        target = [None]*y.shape[1]
        for model, seed in cases:
            x = diff
            if seed:
                job = folder / f"{model}-{seed}"
                marker = read(job/"feature.done")
                require(verified(job, marker) and marker["deps"]["inputs"] == m["files"]["rx.npy"],
                        "stale representation")
                q = np.load(job/"z.npy", allow_pickle=False).reshape(*y.shape[:2], 48)
                x = np.concatenate((x, q), axis=2)
            results = {}
            for j in range(x.shape[1]):
                for label, penalty, degrees, pred in family(x[fit, j], y[fit, j], x[val, j], target[j]):
                    if not seed and label == "default":
                        target[j] = degrees
                    results.setdefault(label, []).append((penalty, degrees, pred))
            for label, values in results.items():
                err2 = (np.stack([v[2] for v in values], axis=1)-y[val])**2
                rms = [np.mean(p)**.5 for p in np.split(err2, ends)]
                yield dict(dataset=name, split=split, model=model, seed=seed, rule=label,
                           penalty_mean=np.mean([v[0] for v in values]), df_mean=np.mean([v[1] for v in values]),
                           df_diff_mean=np.mean(target), files=len(rms), cuts=len(val), rmse_mrad=np.mean(rms))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = []
    for name in PANELS:
        print(name, flush=True)
        data.extend(compute(name, args.work))
    write(args.out / (PREFIX+"sensitivity.csv"), data)
