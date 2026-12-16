"""AS-P11IS. Equal arm-label budgets: 8 calibration parents, 3 motion contexts, anchor only.

The same 192 scoring parents are reused across calibration subsets. No new
network training, driver, hardware I/O or source-platform data access.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.bench.replay import ROOT, check, read_csv, write_table
from tools.p11_arm_sim import assets, sha
from tools.piper.score import H, load_data, metrics

SEEDS = (5101, 5102, 5103)
STAGES = ("random", "pretrained", "source_best", "final")
NAMES = ("absolute_mrad", "delta_mrad", "regret_mrad", "track200_mrad")


def read_predictions(root, out):
    jobs = read_csv(out/"p11_arm_transfer_jobs.csv")+read_csv(out/"p11_arm_checkpoint_jobs.csv")
    result = {}
    for stage in STAGES:
        samples = []
        for seed in SEEDS:
            here = root/f"zero_{stage}_{seed}"
            status = json.loads((here/"train.done").read_text())
            job = [r for r in jobs if r["regime"] == "zero" and int(r["seed"]) == seed
                   and r.get("checkpoint", r["encoder"]) == stage]
            path = here/"pred.npy"
            check(status["exit"] == 0 and len(job) == 1 and int(job[0]["H_train_parents"]) == 0
                  and status["prediction"] == sha(path) == job[0]["prediction_sha"]
                  and status["checkpoint"] == sha(here/"last.pt"), "source prediction integrity")
            samples.append(np.load(path, allow_pickle=False))
        result[stage] = np.stack(samples)
    return result


def ridge(x, y):
    """Per-axis standardized ridge. x [rows, joints, terms], y [rows, joints]."""
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-10] = 1.
    z = ((x-mu)/sd).transpose(1, 0, 2)
    xt = z.transpose(0, 2, 1)
    matrix = xt@z + .001*len(x)*np.eye(x.shape[-1])
    rhs = xt @ (y-y.mean(0)).T[..., None]
    beta = np.linalg.solve(matrix, rhs)[..., 0]/sd
    intercept = y.mean(0)-(mu*beta).sum(-1)
    return lambda u: intercept+(u*beta).sum(-1)


def raw_inputs(x):
    # Last 120 ms only. Align joint measurements with already sent commands.
    q = x["received"]
    origin = q[:, :, -1]
    i = np.array([-24, -20, -16, -12, -8, -4, -1])
    observed = q[:, :, i]-origin[:, :, None]
    history = np.concatenate((observed[:, :, :-1], x["sent"][:, :, i*5+4]-origin[:, :, None]-observed),
                             axis=2).swapaxes(-1, -2)
    plan = x["commands"][:, :, :, ::20]-origin[:, :, None, None]
    velocity = origin-q[:, :, -5]
    previous = x["sent"][:, :, -20]-origin
    return origin, history, plan, velocity, previous


def non_neural(features, ids, test, y):
    """Direct ridge and independent ARX, fitted solely to the same executed anchor labels."""
    _, hist, plan, vel, prev = features
    anchor = plan[ids, :, 0].reshape(24, 10, 6)
    query = plan[test]
    direct = np.empty_like(query)
    for k in range(10):
        fit = np.concatenate([hist[ids].reshape(24, 6, -1), anchor[:, :k+1].swapaxes(-1, -2)], -1)
        predict = np.concatenate([np.broadcast_to(hist[test, :, None], (*query.shape[:3], 6, hist.shape[-1])),
                                  query[..., :k+1, :].swapaxes(-1, -2)], -1)
        direct[..., k, :] = ridge(fit, y[:, k])(predict)
    # The recurrent fit uses the observed previous increment during training only.
    # Future inputs in the actual rollout are the planned prefix and its own outputs.
    dq = np.diff(y, axis=1, prepend=0.)
    past = np.concatenate((vel[ids].reshape(24, 1, 6), dq[:, :-1]), axis=1)
    prior = np.concatenate((prev[ids].reshape(24, 1, 6), anchor[:, :-1]), axis=1)
    design = np.stack((past, anchor-(y-dq), anchor-prior), -1)
    advance = ridge(design.reshape(-1, 6, 3), dq.reshape(-1, 6))
    old = np.broadcast_to(prev[test, :, None], query[..., 0, :].shape)
    change = np.broadcast_to(vel[test, :, None], old.shape)
    state = np.zeros_like(old)
    arx = np.empty_like(query)
    for k in range(10):
        u = query[..., k, :]
        change = advance(np.stack((change, u-state, u-old), -1))
        state, old = state+change, u
        arx[..., k, :] = state
    return direct, arx


def adjusted(pred, ids, test, y, bias_only):
    """The only reference input y has 24 angle traces at 10 horizons and 6 joints."""
    check(y.shape == (24, 10, 6), "unexpected number of calibration traces")
    prior = pred[ids, :, 0].reshape(y.shape).astype(float)
    xc, yc = prior-prior.mean(0), y-y.mean(0)
    slope = 1. if bias_only else ((xc*yc).mean(0)+.01**2)/((xc*xc).mean(0)+.01**2)
    out = slope*pred[test].astype(float)+y.mean(0)-slope*prior.mean(0)
    if bias_only:
        original = pred[test].astype(float)
        np.testing.assert_allclose(out-out[:, :, :1], original-original[:, :, :1], atol=1e-13, rtol=0)
    return out


def evaluate(splits, x, y, predictions):
    ids = np.flatnonzero(splits == "train")
    test = np.flatnonzero(splits != "train")
    blocks = np.random.default_rng(111230).permutation(ids).reshape(24, 8)
    check(len(np.unique(blocks)) == 192 and not np.intersect1d(test, blocks).size, "split violation")
    # Separate scores from all calibration code. Restrict arm training to the executed original plan.
    observations = {k: val[test] for k, val in y.items()}
    inputs = raw_inputs(x)
    zero = inputs[0][:, :, None, None, :]
    anchors = (y["response"][:, :, 0][:, :, H]-zero[:, :, 0])
    anchors[test] = np.nan
    del y

    def score(pred):
        values = metrics(pred+zero[test], observations)
        return np.stack([values[k].mean(1) for k in NAMES], -1)

    rows, panels = [], []
    # The previous first-eight subset is a replay check, excluded from the new average.
    for i, group in enumerate([ids[:8], *blocks], start=-1):
        # Match the AS-P11IT float32 label conversion for all methods.
        labels = ((anchors[group].reshape(24, 10, 6)*20).astype(np.float32)/20).astype(float)
        check(np.isfinite(labels).all(), "invalid arm calibration sample")
        direct, arx = non_neural(inputs, group, test, labels)
        if i == -1:
            # Later plan points cannot alter earlier predictions, including ARX recursion.
            altered = inputs[2].copy()
            altered[test, :, :, 6:] += 0.2
            changed = non_neural((*inputs[:2], altered, *inputs[3:]), group, test, labels)
            for original, new in zip((direct, arx), changed):
                np.testing.assert_array_equal(original[..., :6, :], new[..., :6, :])
        results = dict(ridge=score(direct), arx=score(arx))
        for stage, pred in predictions.items():
            for common in ([False, True] if stage == "source_best" else [False]):
                key = "source_bias" if common else stage
                results[key] = np.mean([score(adjusted(p, group, test, labels, common)) for p in pred], axis=0)
        if i >= 0:
            panels.append(results)
        for method, values in results.items():
            rows.append(dict(group=i, parents="_".join(map(str, group)), calibration_traces=24,
                             scoring_parents=len(test), method=method, **dict(zip(NAMES, values.mean(0)))))
    return rows, panels, splits[test]


def intervals(panels, splits):
    ids = np.stack([np.flatnonzero(splits == group) for group in sorted(set(splits))])
    check(ids.shape == (6, 32), "evaluation strata")
    draw = np.random.default_rng(111217).integers(0, 32, (6, 10_000, 32))
    rows = []
    for ref in panels[0]:
        if ref == "source_best":
            continue
        x = np.stack([p["source_best"] for p in panels])
        y = np.stack([p[ref] for p in panels])
        diff = x-y
        # Reuse of scored parents is explicit. Only the 192 scoring units are bootstrapped.
        by_parent = diff.mean(0)
        for j, metric in enumerate(NAMES):
            by_subset = diff[:, :, j].mean(1)
            samples = by_parent[:, j][ids[np.arange(6)[:, None, None], draw]].mean((0, 2))
            lo, hi = np.quantile(samples, [.025, .975])
            rows.append(dict(method="source_best", reference=ref, metric=metric, scoring_parents=192,
                             subsets=24, avg=x[..., j].mean(), baseline=y[..., j].mean(),
                             mean_diff=by_parent[:, j].mean(), lower95=lo, upper95=hi,
                             subsets_improved=int((by_subset < 0).sum()), min_diff=by_subset.min(),
                             max_diff=by_subset.max()))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT/"local")
    p.add_argument("--cache", type=Path, default=ROOT/"local/p11/h_sim")
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    a = p.parse_args()
    splits, x, y = load_data(a.cache, a.out/"p11_arm_parents.csv", assets(a.assets, False))
    predictions = read_predictions(a.cache/"transfer", a.out)
    # Calibration is forbidden to consume any of these simulator-only counterfactuals.
    y["response"][splits == "train", :, 1:] = np.nan
    rows, panels, tests = evaluate(splits, x, y, predictions)
    prior = read_csv(a.out/"p11_arm_checkpoint_scores.csv")
    for key in NAMES:
        prev = next(float(r["avg"]) for r in prior if r["checkpoint"] == "source_best"
                    and r["regime"] == "short" and r["split"] == "pooled" and r["metric"] == key)
        now = next(r[key] for r in rows if r["method"] == "source_best" and r["group"] == -1)
        check(abs(now-prev) < 1e-7, "failed prior calibration replay")
    write_table(a.out/"p11_arm_short_subsets.csv", rows)
    write_table(a.out/"p11_arm_short_paired.csv", intervals(panels, tests))
    print("24 disjoint anchor subsets, 192 reused scoring parents, four replay metrics checked.")


if __name__ == "__main__":
    main()
