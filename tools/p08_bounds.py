"""AS-P08B. Cross-calibration on the already scored P07 nominal novel panel.

No new training or independent confirmatory data. Default: check the public
primary tables. --replay also tests the two alternative calibration protocols.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local/p07"
OUT = ROOT / "results"
GAINS = np.array([0., .20, .40, .60, .85])
STEP = np.abs(GAINS[:, None]-GAINS[None, :])/.85
EYE = np.eye(5, dtype=bool)
DEN = np.where(EYE, 1., STEP)
TRI = np.triu_indices(5, k=1)
PARENTS = tuple(f"P07_{i:03d}" for i in range(1, 65))
MODELS = (("wide2", 0), ("full", 5101), ("full", 5102), ("full", 5103))
METHODS = ("traj_raw", "effect_raw", "traj_gap", "effect_gap", "effect_flat",
           "direct", "direct_step", "direct_scaled")
CONFIGS = ((64, 90), (64, 95), (4, 90))
COUNTS = ("score_hit", "covered_parent", "covered_pairs", "certified", "false_cert", "switch_fixed")
MEANS = ("width", "raw", "fixed", "cal_fixed", "back_fixed", "back_cal", "back_upper")
PEAKS = ("worst_raw", "worst_fixed", "worst_cal", "worst_upper")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(tag):
    with (OUT / f"{tag}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(tag, rows, write):
    if write:
        with (OUT / f"{tag}.csv").open("w", encoding="utf-8", newline="") as f:
            sink = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            sink.writeheader()
            sink.writerows(rows)
    old = read(tag)
    check(len(old) == len(rows), f"{tag} length")
    for a, b in zip(rows, old):
        check(list(a) == list(b), f"{tag} columns")
        for k, value in a.items():
            if isinstance(value, str):
                check(b[k] == value, f"{tag} {k}")
            else:
                check(abs(value - float(b[k])) <= 1e-9, f"{tag} {k}")


def rms(a):
    return np.sqrt(np.mean(a*a, axis=-1))


def gap(cost):
    return cost[..., :, None]**2 - cost[..., None, :]**2


def pair_norm(waves):
    # Direct differences preserve small pair contrasts.
    return np.stack([rms(waves-v[..., None, :]) for v in np.moveaxis(waves, -2, 0)], axis=-1)


def geometry(y, ref):
    """Quantities available before the response, no label inputs."""
    c = rms(y-ref)
    distance = pair_norm(y)
    minimum = np.minimum(c[..., :, None], c[..., None, :])
    scaled = np.maximum(1e-10, c[..., :, None]+c[..., None, :])*STEP
    return c, distance, minimum, scaled


def coefficients(geom, method):
    # effect_flat removes all hand-specified gain spacing information.
    step = 1. if method == "effect_flat" else STEP
    return step*(2.+step), 2.*(geom[1]+geom[2]*step)


def upper(method, geom, bound):
    # G_ij = J_i^2 - J_j^2. L_ij = -U_ji and G_ii = 0 by construction.
    c = geom[0]
    t = bound[:, None, None, None]
    if method.startswith("traj"):
        u = (c[..., :, None]+t)**2 - np.maximum(0., c[..., None, :]-t)**2
    elif method.startswith("effect"):
        a, b = coefficients(geom, method)
        u = gap(c)+t*(b+a*t)
    elif method == "direct_scaled":
        u = gap(c)+t*geom[3]
    else:
        u = gap(c)+t*(STEP if method == "direct_step" else 1.)
    return np.where(EYE, 0., u)


def scores(y, truth, cost, geom):
    """Maximum over 8 histories, two controllers and all five candidate gains."""
    c = geom[0]
    g = gap(cost)
    err = g-gap(c)
    delta = np.abs(err)
    max_parent = lambda z: z.reshape(len(z), -1).max(1)
    trajectory = max_parent(rms(y-truth))
    effect = np.maximum(trajectory, max_parent(pair_norm(y-truth)/DEN))
    # Invert the one-sided upper gap, including clipping the lower cost at zero.
    # Swapping i,j handles the lower gap, so take the max over ordered pairs.
    i, j = c[..., :, None], c[..., None, :]
    small = np.maximum(err, 0.)/np.maximum(2*(i+j), 1e-12)
    traj_gap = np.where((small <= j) & (i+j > 1e-12), small, np.maximum(0., np.sqrt(np.maximum(g, 0.))-i))
    # Stable positive root of a*t^2 + b*t = |G-Ghat|, ignoring the diagonal.
    def effect_score(method):
        a, b = coefficients(geom, method)
        denom = np.sqrt(b*b+4*a*delta)+b
        return max_parent(np.divide(2*delta, denom, out=np.zeros_like(delta), where=denom > 0))

    result = dict(traj_raw=trajectory, effect_raw=effect, traj_gap=max_parent(traj_gap),
                  effect_gap=effect_score("effect_gap"), effect_flat=effect_score("effect_flat"),
                  direct=max_parent(delta), direct_step=max_parent(delta/DEN),
                  direct_scaled=max_parent(delta/np.where(EYE, 1., geom[3])))
    for method, score in result.items():
        high = upper(method, geom, score)
        check(np.isfinite(score).all() and np.all(g <= high+1e-8), f"{method} formula")
    return result


def threshold(score, folds, pct):
    # Same positions in each array belong to one independent simulated parent.
    ids = np.arange(64) % folds
    n = 64-64//folds
    order = ((n+1)*pct+99)//100
    check(1 <= order <= n, "calibration rank")
    limit = np.zeros(64)
    for k in range(folds):
        limit[ids == k] = np.sort(score[ids != k])[order-1]
    return limit, n, order


def fold_fixed(cost, folds):
    out = np.empty((64, 16), int)
    ids = np.arange(64) % folds
    for k in range(folds):
        train = cost[ids != k].reshape(-1, 2, 5)
        out[ids == k] = np.tile(train.mean(0).argmin(-1), 8)
    return out


def choices(geom, high):
    picked = geom[0].argmin(-1)
    cert = np.all(np.where(EYE, -np.inf, high) < 0., axis=-1)
    ok = cert.any(-1)
    check(np.all(cert.sum(-1) <= 1) and np.all(~ok | (cert.argmax(-1) == picked)), "rank")
    robust = high.max(-1).argmin(-1)
    return picked, ok, robust


def evaluate(cost, geom, method, score, fixed, folds, pct):
    limit, _, _ = threshold(score, folds, pct)
    high = upper(method, geom, limit)
    picked, ok, robust = choices(geom, high)
    loss = cost-cost.min(-1, keepdims=True)
    def regret(ix):
        return np.take_along_axis(loss, ix[..., None], -1)[..., 0]
    raw = regret(picked)
    fix, cal = loss[..., -1], regret(fixed)
    back = [np.where(ok, raw, alternative) for alternative in (fix, cal, regret(robust))]
    transpose = lambda z: z.swapaxes(-2, -1)
    hit = gap(cost) <= high+1e-8
    count = ((hit & transpose(hit))[:, :, TRI[0], TRI[1]]).sum((1, 2))
    width = (high+transpose(high))[:, :, TRI[0], TRI[1]].mean((1, 2))
    incorrect = (ok & (raw > 1e-7)).sum(1)
    check(np.all(incorrect[count == 160] == 0), "wrong certified choice under simultaneous coverage")
    if not method.endswith("_raw"):
        check(np.array_equal(count == 160, score <= limit), "parent score equivalence")
    data = dict(score=score, threshold=limit, score_hit=(score <= limit).astype(int),
                covered_parent=(count == 160).astype(int), covered_pairs=count,
                certified=ok.sum(1), false_cert=incorrect, switch_fixed=(ok & (picked != 4)).sum(1),
                width=width)
    data.update({k: z.mean(-1) for k, z in zip(MEANS[1:], [raw, fix, cal, *back])})
    data.update({k: z.max(-1) for k, z in zip(PEAKS, [raw, *back])})
    return [dict(parent_id=p, **{k: z[i].item() for k, z in data.items()}) for i, p in enumerate(PARENTS)]


def panel():
    from scipy.io import loadmat

    meta = read("p07_manifest")
    ix = [i for i, r in enumerate(meta) if r["source"] in ("unseen", "unseen_gear")]
    check([(meta[i]["parent_id"], meta[i]["source"], meta[i]["moving"], meta[i]["member"]) for i in ix] ==
          [(p, s, str(m), a) for p in PARENTS for s in ("unseen", "unseen_gear")
           for m in (0, 1) for a in ("A", "B")], "nominal novel layout")
    r = loadmat(LOCAL / "confirm_inputs.mat", variable_names=["ref"])["ref"][:, ix]
    q = loadmat(LOCAL / "confirm_labels.mat", variable_names=["q"])["q"][:, ix]
    for k, i in enumerate(ix):
        for x, key in ((q, "q"), (r, "reference")):
            check(sha256(x[:, k].astype("<f4").tobytes(order="F")).hexdigest() ==
                  meta[i][key+"_sha256"], f"{key} hash")
    ref = 1000*r.T.astype(float).repeat(2, axis=0).reshape(64, 16, 1, 200)
    truth = 1000*q.transpose(1, 2, 3, 0).astype(float).reshape(64, 16, 5, 200)
    cost = rms(truth-ref)
    for policy in ("zero", "value"):
        for model, seed in MODELS:
            receipt = next(row for row in read("p07_predictions") if row["policy"] == policy and
                           row["model"] == model and int(row["seed"]) == seed)
            with np.load(LOCAL / "pred" / f"{policy}_{model}_{seed}.npz") as f:
                y, choice = f["qhat"], f["choice"]
            check(sha256(y.astype("<f4").tobytes()).hexdigest() == receipt["qhat_sha"] and
                  sha256(choice.astype("<i8").tobytes()).hexdigest() == receipt["choice_sha"], "prediction")
            y = 1000*y[0, ix].astype(float).reshape(64, 16, 5, 200)
            geom = geometry(y, ref)
            np.testing.assert_array_equal(geom[0].argmin(-1), choice[0, ix].reshape(64, 16))
            stats = scores(y, truth, cost, geom)
            for folds, pct in CONFIGS:
                fixed = fold_fixed(cost, folds)
                for method in METHODS:
                    key = dict(policy=policy, model=model, seed=seed, method=method)
                    rows = evaluate(cost, geom, method, stats[method], fixed, folds, pct)
                    yield key, folds, pct, rows


def summarize(key, folds, pct, rows, baseline):
    check(tuple(r["parent_id"] for r in rows) == PARENTS, "parent order")
    col = lambda k: np.array([float(r[k]) for r in rows])
    limit, n, rank = threshold(col("score"), folds, pct)
    np.testing.assert_allclose(limit, col("threshold"), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(col("score") <= limit, col("score_hit"))
    np.testing.assert_array_equal(col("covered_parent"), col("covered_pairs") == 160)
    check(all(np.all(np.isfinite(col(k)) & (col(k) >= 0)) for k in (*COUNTS, *MEANS, *PEAKS)) and
          np.all(col("covered_parent") >= col("score_hit")) and
          np.all(col("covered_pairs") <= 160) and np.all(col("certified") <= 16) and
          np.all(col("switch_fixed") <= col("certified")) and
          np.all(col("false_cert") <= col("certified")), "coverage counts")
    stub = dict(**key, folds=folds, target_pct=pct, n_cal=n, rank=rank, parents=64, decisions=1024,
                pairs=10240, **{k: int(col(k).sum()) for k in COUNTS},
                **{k: col(k).mean() for k in MEANS}, **{k: col(k).max() for k in PEAKS})
    old = baseline[key["policy"], key["model"], key["seed"]]
    np.testing.assert_allclose([stub["raw"], stub["fixed"]], [float(old["regret"]),
                               float(old["fixed"])-float(old["oracle"])], atol=1e-8, rtol=0)
    return stub


def self_test():
    rng = np.random.default_rng(88128)
    q = rng.normal(size=(64, 16, 5, 4))
    y = rng.normal(size=q.shape)
    ref = rng.normal(size=(64, 16, 1, 4))
    ref[0] = 0.
    y[0] = 0.
    cost = rms(q-ref)
    geom = geometry(y, ref)
    stats = scores(y, q, cost, geom)
    check(not choices(geom, gap(geom[0]))[1][0].any(), "ties must not certify")
    exact = geometry(q, ref)
    for m in METHODS:
        upper_exact = upper(m, exact, np.zeros(64))
        np.testing.assert_allclose(upper_exact, gap(cost), atol=1e-12)
        for folds, pct in CONFIGS:
            held = np.arange(64) % folds == 0
            s = stats[m]
            change = np.where(held, 1e9, s)
            np.testing.assert_array_equal(threshold(s, folds, pct)[0][held],
                                          threshold(change, folds, pct)[0][held])
            c = cost.copy()
            c[held] *= 1e6
            np.testing.assert_array_equal(fold_fixed(cost, folds)[held], fold_fixed(c, folds)[held])
    print("PASS synthetic bounds, ties, exact forecasts and held-out parent isolation")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true", help="recompute from P07 frozen forecasts and labels")
    p.add_argument("--write", action="store_true", help="publish only P08B tables")
    p.add_argument("--self-test", action="store_true")
    opts = p.parse_args()
    if opts.write and not opts.replay:
        p.error("--write requires --replay")
    self_test()
    if opts.self_test:
        return
    baseline = {(r["policy"], r["model"], int(r["seed"])): r for r in read("p07_score_runs")
                if r["view"] == "nominal" and r["controller"] == "equal" and r["group"] == "novel"}
    primary, other = [], []
    if opts.replay:
        for key, folds, pct, rows in panel():
            if (folds, pct) == CONFIGS[0]:
                primary.extend(dict(**key, **r) for r in rows)
            else:
                other.append(summarize(key, folds, pct, rows, baseline))
        table("p08_bounds_parents", primary, opts.write)
        table("p08_bounds_sensitivity", other, opts.write)
    else:
        primary = read("p08_bounds_parents")
    runs = []
    for index in range(0, len(primary), 64):
        rows = primary[index:index+64]
        key = {k: rows[0][k] for k in ("policy", "model", "seed", "method")}
        check(all(all(r[k] == v for k, v in key.items()) for r in rows), "group keys")
        key["seed"] = int(key["seed"])
        runs.append(summarize(key, *CONFIGS[0], rows, baseline))
    expected = {(p, m, s, k) for p in ("zero", "value") for m, s in MODELS for k in METHODS}
    check(len(primary) == 64*len(expected) and len(runs) == len(expected) and
          {(r["policy"], r["model"], r["seed"], r["method"]) for r in runs} == expected, "panel size")
    table("p08_bounds", runs, opts.write)
    print(f"PASS {len(primary)} parent rows, {len(runs)} primary runs, {len(other)} sensitivity runs")


if __name__ == "__main__":
    main()
