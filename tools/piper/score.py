"""AS-P11I. Causal 20–200 ms forecasts on frozen PiPER-H simulations."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.bench.replay import ROOT, check, read_csv, write_table
from tools.p11_arm_sim import MOTIONS, SPLITS, assets, fk, sha

MODES = ("independent", "chain", "dense", "shuffle")
H = np.arange(19, 200, 20)
# New, development-only evaluation. Each parent has three related contexts.
FEATURES = ("received", "sent", "commands")
LABELS = ("response", "reference", "tip", "clipped_steps")


def mask(mode):
    i = np.arange(6)
    if mode == "independent":
        return np.eye(6, dtype=bool)
    if mode == "dense":
        return np.ones((6, 6), dtype=bool)
    if mode == "shuffle":
        i = np.array([0, 3, 1, 4, 2, 5])
    check(mode in ("chain", "shuffle"), "unknown graph")
    return np.abs(i[:, None]-i) <= 1


def load_data(cache, manifest, src):
    rows = read_csv(manifest)
    check(len(rows) == 384 and len({r["signature"] for r in rows}) == 1, "simulation lineage")
    columns = {k: [] for k in FEATURES+LABELS}
    splits = []
    for i, row in enumerate(rows):
        file = cache/f"parent_{i:04}.npz"
        stamp = json.loads(file.with_suffix(".done").read_text())
        check(stamp["exit"] == 0 and row["signature"] == stamp["signature"]
              and stamp["sha256"] == row["sha256"] == sha(file), "integrity")
        with np.load(file, allow_pickle=False) as batch:
            check(i == int(row["parent"]) == int(batch["parent"]) == stamp["parent"]
                  and str(batch["split"]) == row["split"] == SPLITS[i % len(SPLITS)], "split")
            for name in columns:
                columns[name].append(batch[name])
        splits.append(row["split"])
    data = {k: np.stack(v) for k, v in columns.items()}
    check(data["response"].shape == (384, 3, 7, 200, 6)
          and all(np.isfinite(y).all() for y in data.values()), "data shape or value")
    x = {k: data[k] for k in FEATURES}
    y = {k: data[k] for k in LABELS}
    y["target_tip"] = np.stack([fk(src, q) for q in data["reference"][:, :, -1].reshape(-1, 6)]
                               ).reshape(384, 3, 3)
    return np.array(splits), x, y


def causal(x):
    """Only inputs already visible at the cut and a strictly preceding command prefix."""
    last = x["received"][:, :, -1:, :]
    idx = [-32, -28, -24, -20, -16, -12, -8, -4, -3, -2, -1]
    q = x["received"][:, :, idx]
    g = x["sent"][:, :, np.array(idx)*5+4]
    # Future input for the first 20 ms sample is the t=0 plan point.
    future = x["commands"][:, :, :, ::20] - last[:, :, None]
    context = np.concatenate([last, np.diff(q, axis=2), g-q], axis=2)
    return context.swapaxes(-1, -2), future.swapaxes(-1, -2), last


def regress(x, y, train):
    """Ridge per axis, endpoint and graph, sharing all seven plans as equal-weight rows."""
    context, future, last = causal(x)
    targets = y["response"][:, :, :, H] - last[:, :, None]
    predictions = {}
    for mode in MODES:
        out = np.empty_like(targets)
        for joint, take in enumerate(mask(mode)):
            hist = np.broadcast_to(context[:, :, None], (*future.shape[:-1], context.shape[-1]))
            for k in range(len(H)):
                design = np.concatenate((hist[..., take, :], future[..., take, :k+1]), axis=-1)
                X = design.reshape(*targets.shape[:3], -1)
                Xd = X[train].reshape(-1, X.shape[-1])
                mu, sd = Xd.mean(0), Xd.std(0)
                sd[sd < 1e-10] = 1.
                P = (Xd-mu)/sd
                t = targets[train, :, :, k, joint].reshape(-1)
                w = np.linalg.solve(P.T @ P + np.eye(P.shape[1])*(len(t)*.001),
                                    P.T @ (t-t.mean()))
                out[..., k, joint] = ((X-mu)/sd) @ w + t.mean()
        predictions["ridge_"+mode] = out + last[:, :, None]
    return predictions


def metrics(prediction, y):
    actual = y["response"][:, :, :, H]
    reference = y["reference"][:, :, None, H]
    check(prediction.shape == actual.shape and np.isfinite(prediction).all(), "prediction")
    def norm(e, axes):
        return np.mean(e**2, axis=axes)**.5*1000
    # Both ranking and regret use the ten scored instants. Also retain tracking over every ms.
    error = prediction-actual
    predicted = norm(prediction-reference, (-1, -2))
    cost = norm(actual-reference, (-1, -2))
    continuous = norm(y["response"]-y["reference"][:, :, None], (-1, -2))
    choice = predicted.argmin(2)
    selected = np.indices(choice.shape)
    selected = (*selected, choice)
    endpoint = (y["tip"][selected]-y["target_tip"])*1000
    return dict(absolute_mrad=norm(error, (-1, -2, -3)),
                delta_mrad=norm(error[:, :, 1:]-error[:, :, :1], (-1, -2, -3)),
                regret_mrad=cost[selected]-cost.min(2), hit=(choice == cost.argmin(2)).astype(float),
                choice=choice, track200_mrad=continuous[selected],
                nominal200_mrad=continuous[:, :, 0], tcp_end_mm=np.linalg.norm(endpoint, axis=2),
                clip_ms=y["clipped_steps"][selected])


def write_scores(scores, splits, out, prefix, reference):
    rows, parent_rows, paired = [], [], []
    for key in dict.fromkeys(splits.tolist()):
        if key == "train":
            continue
        parents = np.where(splits == key)[0]
        n = len(parents)
        draws = np.random.default_rng(111217).integers(0, n, (10000, n))
        for mode, performance in scores.items():
            for axis, motion in enumerate(MOTIONS):
                fields = {k: v[parents, axis] for k, v in performance.items()}
                for j, i in enumerate(parents):
                    parent_rows.append(dict(parent=i, split=key, motion=motion, method=mode,
                                            **{k: v[j] for k, v in fields.items()}))
                rows.append(dict(split=key, motion=motion, method=mode, parents=n, trajectories=n*7,
                                 **{k: v.mean() for k, v in fields.items() if k != "choice"}))
            if mode == reference:
                continue
            for measure in ("absolute_mrad", "delta_mrad", "regret_mrad", "track200_mrad"):
                # Average the three dependent contexts within a parent before sampling.
                error = performance[measure][parents].mean(1)
                base = scores[reference][measure][parents].mean(1)
                contrast = error-base
                lo, hi = np.quantile(contrast[draws].mean(1), [.025, .975])
                paired.append(dict(split=key, method=mode, reference=reference, metric=measure,
                                   parents=n, avg=error.mean(), baseline=base.mean(), mean_diff=contrast.mean(),
                                   lower95=lo, upper95=hi))
    write_table(out/f"{prefix}_scores.csv", rows)
    write_table(out/f"{prefix}_paired.csv", paired)
    write_table(out/f"{prefix}_trajectories.csv", parent_rows)
    return paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT/"local")
    p.add_argument("--cache", type=Path, default=ROOT/"local/p11/h_sim")
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    a = p.parse_args()
    splits, x, y = load_data(a.cache, a.out/"p11_arm_parents.csv", assets(a.assets, False))
    predictions = regress(x, y, splits == "train")
    q = x["received"]
    hold = np.broadcast_to(q[:, :, -1, None, None], (*q.shape[:2], 7, 10, 6))
    cv = hold + (q[:, :, -1]-q[:, :, -9])[:, :, None, None]*((H+3)/40)[:, None]
    scores = {k: metrics(v, y) for k, v in dict(hold=hold, cv=cv, **predictions).items()}
    paired = write_scores(scores, splits, a.out, "p11_arm_ridge", "ridge_independent")
    print("ridge", [(r["split"], r["mean_diff"]) for r in paired
                    if r["method"] == "ridge_chain" and r["metric"] == "delta_mrad"])


if __name__ == "__main__":
    main()
