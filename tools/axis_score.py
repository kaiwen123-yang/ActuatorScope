"""Score AS-009A or AS-009S to mrad. Run after predictions and choices are frozen."""
import argparse
from hashlib import sha256

import numpy as np
from scipy.io import loadmat

from causal_kernel import (LOCAL, VIEWS, branches, digest, p95, read_rows,
                           rms, write_rows)

MODELS = ("hold", "drive", "residual", "state", "paired", "kernel")
SEEDS = (5101, 5102, 5103)
STRIDES = (10, 17)
DRAWS = np.random.default_rng(92026).integers(96, size=(2000, 96))


def shifted_array(key):
    a = loadmat(LOCAL / "branches/shifted.mat", variable_names=[key])[key]
    assert a.shape == (200, 384, 9)
    for k, row in enumerate(read_rows("shifted_manifest.csv")):
        assert digest(a[:, :, k]) == row[key + "_sha256"]
    return a.transpose(1, 2, 0)


def parent(x):
    """Preserve the four members of each parent during resampling."""
    assert x.shape == (384,)
    return x.reshape(2, 96, 2).mean((0, 2))


def ci(x):
    means = parent(x)[DRAWS].mean(-1)
    return np.quantile(means, [.025, .975])


def cache(model, stride, seed, shifted):
    stem = f"{model}_{stride}_{seed}"
    if shifted:
        path = LOCAL / "shifted" / (stem + ".npz")
    elif model == "kernel":
        base = LOCAL / f"causal_kernel_{stride}"
        return np.load(str(base)+"_all.npy"), np.load(str(base)+"_choices.npy"), {}
    else:
        path = LOCAL / "axis" / (stem + ".npz")
    with np.load(path) as z:
        extra = {}
        if not shifted:
            log = z["log"]
            assert log.shape == (600, 2) and np.isfinite(log).all() and z["params"] == 21111
            extra = dict(loss_first=float(log[0, 0]), loss_last=float(log[-1, 0]),
                         max_preclip_norm=float(log[:, 1].max()),
                         weights_sha256=sha256(path.with_suffix(".msgpack").read_bytes()).hexdigest())
        return z["qhat"], z["choice"], extra


def score(shifted=False):
    manifest = [r for r in read_rows("continuous_manifest.csv") if r["split"] == "val"]
    parents = [r["parent_id"] for r in manifest]
    assert parents[::2] == parents[1::2] and parents[:192] == parents[192:] and len(set(parents)) == 96
    assert [int(r["moving"]) for r in manifest] == [0]*192+[1]*192
    labels = [r for r in read_rows("shifted_manifest.csv" if shifted else "branch_manifest.csv")
              if r["split"] == "val"]
    num = 9 if shifted else 5
    cuts = [int(r["unchanged_ms"]) for r in labels]
    get = shifted_array if shifted else lambda key: branches("val", key)
    plan = get("plan").astype(float)
    # Require complete frozen choices for both history spacings before opening labels.
    configs = [(m, s, seed) for m in MODELS for s in STRIDES
               for seed in ((0,) if m == "kernel" else SEEDS)]
    for config in configs:
        pred, choice, _ = cache(*config, shifted)
        assert pred.shape == (2, 384, 9, 200) and np.isfinite(pred).all()
        assert np.array_equal(choice, rms(pred[:, :, :num]-plan[None, :, :1]).argmin(-1))
    y = get("q").astype(float)
    costs = rms(y[:, :num]-plan[:, :1])*1000
    optimum = costs.min(-1)
    assert np.allclose(costs[:, 0]/1000, [float(r["original"]) for r in read_rows("choice_costs.csv")],
                       atol=1e-8, rtol=0.)
    runs, effects, groups, comparisons, by_parent = [], [], [], [], []
    values = {}
    prefix_max = 0.
    for model, stride, seed in configs:
        preds, choices, extra = cache(model, stride, seed, shifted)
        for v, view in enumerate(VIEWS):
            key = dict(model=model, stride_ms=stride, view=view, seed=seed)
            f = preds[v].astype(float)
            err = (f-y)*1000
            response = []
            for k, b in enumerate(cuts[1:], 1):
                assert np.array_equal(y[:, k, :b], y[:, 0, :b])
                early = np.abs(f[:, k, :b]-f[:, 0, :b]).max()*1000
                assert early < .001
                prefix_max = max(prefix_max, early)
                metric = None
                source = None
                if b < 200:
                    delta = rms(err[:, k, b:]-err[:, 0, b:])
                    metric = delta.mean()
                    source = 1000*rms(y[:, k, b:]-y[:, 0, b:]).mean()
                    if k < num:
                        response.append(delta)
                effects.append(dict(**key, branch=labels[k]["branch"], unchanged=b,
                                    max_prefix_mrad=early, true_effect_mrad=source, error_mrad=metric))
            chosen = costs[np.arange(384), choices[v]]
            measures = dict(q=rms(err[:, 0]), effect=np.mean(response, axis=0), regret=chosen-optimum)
            values.setdefault((model, stride, view), []).append(measures)
            runs.append(dict(**key, parents=96, traces=384, plans=num,
                             **{f"q{t}": rms(err[:, 0, :t]).mean() for t in (20, 50, 100)},
                             **{k: a.mean() for k, a in measures.items()},
                             **{k+"_p95": p95(a) for k, a in measures.items()},
                             worse_than_original=np.sum(chosen > costs[:, 0]+1e-7),
                             worst_regret=measures["regret"].max(),
                             forecast_sha256=sha256(preds[v].astype("<f8").tobytes()).hexdigest(),
                             **(dict.fromkeys(("loss_first","loss_last","max_preclip_norm","weights_sha256")) | extra)))
    avgs = {}
    for (model, stride, view), replicates in values.items():
        row = dict(model=model, stride_ms=stride, view=view, runs=len(replicates),
                   original_regret=(costs[:, 0]-optimum).mean())
        avgs[model, stride, view] = means = {}
        for k in ("q", "effect", "regret"):
            matrix = np.stack([r[k] for r in replicates])
            a = means[k] = matrix.mean(0)
            row[k] = a.mean()
            row[k+"_p95"] = np.mean([p95(z) for z in matrix])
            row[k+"_seed_sd"] = matrix.mean(1).std(ddof=1) if len(matrix)>1 else None
            row[k+"_lo"], row[k+"_hi"] = ci(a)
            row[k+"_rest"], row[k+"_moving"] = a[:192].mean(), a[192:].mean()
        groups.append(row)
        for i, name in enumerate(parents[:192:2]):
            by_parent.append(dict(model=model, stride_ms=stride, view=view, parent=name,
                                  **{k: parent(a)[i] for k, a in means.items()}))
        print(model, stride, view, *(f"{row[k]:.5f}" for k in ("q","q_p95","effect","effect_p95","regret")))
    for s in STRIDES:
        for v in VIEWS:
            for a, b in (("drive","hold"), ("residual","drive"), ("state","residual"),
                         ("paired","state"), ("paired","drive"), ("paired","kernel"), ("state","kernel")):
                for k in ("q", "effect", "regret"):
                    x, y0 = avgs[a, s, v][k], avgs[b, s, v][k]
                    diff = x-y0
                    lo, hi = ci(diff)
                    comparisons.append(dict(model=a, reference=b, stride_ms=s, view=v, metric=k,
                                            delta=diff.mean(), lo=lo, hi=hi, parents_better=(parent(diff)<0).sum(),
                                            relative_gain_pct=100*(1-x.mean()/y0.mean())))
    print("Peak prefix difference in mrad", prefix_max)
    if not shifted:
        for ref in read_rows("causal_kernel.csv")[:4]:
            a = avgs["kernel", int(ref["interval_ms"]), ref["view"]]
            for k, col in zip(("q","effect","regret"), ("q_rmse_200_rad","effect_rmse_rad","regret_rad")):
                assert abs(a[k].mean()-1000*float(ref[col])) < 1e-9
    tag = "shifted" if shifted else "axis"
    for name, data in (("runs", runs), ("effects", effects), ("summary", groups),
                       ("comparisons", comparisons), ("parents", by_parent)):
        write_rows(tag+"_"+name+".csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shifted", action="store_true")
    score(parser.parse_args().shifted)
