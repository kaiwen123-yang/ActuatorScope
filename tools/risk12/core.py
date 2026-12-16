"""AS-P12Q. Compare proposed decisions with the fixed G0 decision, in mrad."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

SEEDS = (5101, 5102, 5103)
PARENTS = {"train": (0, 512), "validation": (512, 640), "calibration": (640, 768)}
Q_ROOT = 12121671
CONFIG = dict(alpha=.10, confidence=.5, v_quantile=.75, trees=96, leaf=32, folds=5,
              model_seed=12121670, repeat_root=Q_ROOT, boot_seed=111217,
              sim_seeds=SEEDS, worlds=8, train_parents=512, cal_parents=128,
              validation_parents=128, extra_development=256, threshold_ties="fall_back",
              gain_unit="mrad", base="G0", decision_count_per_parent=8, actions=7)
TOL = 1e-8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def pin(path, obj):
    payload = json.dumps(obj, sort_keys=True, allow_nan=False)
    if path.exists():
        require(path.read_text(encoding="utf-8") == payload, "different locked protocol or inputs")
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(payload)
    return digest(path)


def array_sha(*arrays):
    h = hashlib.sha256()
    for v in arrays:
        h.update(np.ascontiguousarray(v, "<f4").tobytes())
    return h.hexdigest()


def save_npz(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **data)
    os.replace(tmp, path)


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def pick(x, i):
    return x[np.arange(len(i)), i]


def improvement(cost, fb):
    return pick(cost, fb)[:, None] - cost


def worlds(rollouts, scores, reference):
    """Build candidate features with no access to labels, true parameters or family IDs."""
    n = len(reference)
    require(rollouts.shape == (n, 8, 7, 200) and scores.shape == (n, 8), "bank contract")
    w = 1/(1+10*scores)
    w /= w.sum(1, keepdims=True)
    def avg(v):
        return np.einsum("bw,bwj->bj", w, v)
    c = rms(rollouts-reference[:, None, None])
    trajectory = rms(np.einsum("bw,bwjt->bjt", w, rollouts)-reference[:, None])
    mean = avg(c)
    fb = c[:, 0].argmin(1)
    base = np.take_along_axis(c, fb[:, None, None], axis=-1)
    pair = base-c
    gain = avg(pair)
    spread = np.sqrt(avg((pair-gain[:, None])**2))
    info = mean.min(1)-np.sum(w*c.min(2), axis=1)
    require(info.min() >= -1e-8, "negative information")
    info = np.maximum(0., info)
    # Predicted response displacement relative to the same history's G0 choice.
    anchor = np.take_along_axis(rollouts, fb[:, None, None, None], axis=2)
    distance = rms(rollouts-anchor)
    scale = .075+spread+.1*np.abs(gain)
    scalar = (info, scores[:, 0], np.min(scores, axis=1), (w*w).sum(1), w[:, 0],
              (w*c.min(2)).sum(1), pick(mean, fb))
    common = [np.broadcast_to(a[:, None], gain.shape) for a in scalar]
    features = np.stack([
        gain/scale, spread, scale, pair[:, 0]/scale, improvement(trajectory, fb)/scale,
        avg((pair > TOL).astype(float)), avg((pair < -TOL).astype(float)),
        pair.min(1)/scale, pair.max(1)/scale, avg(np.abs(pair))/scale,
        avg((np.abs(c-c.min(2, keepdims=True)) < TOL).astype(float)),
        distance[:, 0], avg(distance), np.sqrt(avg((distance-avg(distance)[:, None])**2)),
        mean, mean-mean.min(1, keepdims=True), *common,
    ], axis=2)
    require(np.isfinite(features).all(), "bad features")
    return dict(fb=fb, mean=mean, track=trajectory, gain=gain, V=info, scale=scale,
                X=features, spread=spread)


def bank(y, score, ref):
    parts = [worlds(y[i:i+64].astype(float)*1000, score[i:i+64].astype(float), ref[i:i+64])
             for i in range(0, len(ref), 64)]
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def fit(data, train_cost):
    """Nested by parent. OOF residuals supply auxiliary scale labels only."""
    from sklearn.ensemble import ExtraTreesRegressor
    def tree(seed):
        return ExtraTreesRegressor(n_estimators=CONFIG["trees"], min_samples_leaf=CONFIG["leaf"],
                                   max_features=.8, random_state=seed, n_jobs=1)
    n = len(train_cost)
    require(n == CONFIG["train_parents"]*8, "training fold")
    active = np.arange(7) != data["fb"][:, None]
    x = data["X"][active]
    y = improvement(train_cost, data["fb"])
    target = ((y-data["gain"])/data["scale"])[active]
    # Every parent contributes 8 histories and 6 alternatives. Keep them in one fold.
    p = np.repeat(np.arange(n//8), 8*6)
    folds = np.random.default_rng(CONFIG["model_seed"]).permutation(n//8)[p] % CONFIG["folds"]
    oof = np.full(len(x), np.nan)
    for k in range(CONFIG["folds"]):
        held = folds == k
        reg = tree(CONFIG["model_seed"]+k+1)
        reg.fit(x[~held], np.clip(target[~held], -6., 6.))
        oof[held] = reg.predict(x[held])
    require(np.isfinite(oof).all(), "missing OOF rows")
    point = tree(CONFIG["model_seed"]).fit(x, np.clip(target, -6., 6.))
    radius = tree(CONFIG["model_seed"]+6).fit(x, np.abs(target-oof))
    high = float(np.quantile(data["V"], CONFIG["v_quantile"]))
    return point, radius, dict(n=len(x), folds=CONFIG["folds"], high=high,
                               median_oof_mrad=float(np.median(np.abs(target-oof)*data["scale"][active])),
                               oof_sha=array_sha(oof), train_cost_sha=array_sha(train_cost))


def choose(data, models, fork):
    """Each history makes its own choice. Thresholds never see its other seven histories."""
    point, radius, _ = models
    n = len(data["fb"])
    fb = data["fb"]
    proposed = dict(cost8=data["gain"], trajectory8=improvement(data["track"], fb))
    x = data["X"].reshape(n*7, -1)
    fitted = data["gain"]+data["scale"]*point.predict(x).reshape(n, 7)
    widths = .005+data["scale"]*np.maximum(.05, radius.predict(x).reshape(n, 7))
    fitted[np.arange(n), fb] = 0
    proposed["pair"] = fitted
    require(len(fork) == 3, "missing seed")
    proposed["fork_mean"] = improvement(np.mean(fork, axis=0), fb)
    for seed, costs in zip(SEEDS, fork, strict=True):
        proposed[f"fork_{seed}"] = improvement(costs, fb)
    out = dict(fb=fb, V=data["V"], sigma=widths, pair_all=fitted)
    for name, hat in proposed.items():
        idx = hat.argmax(1)
        # argmax of improvement gives the same tie rule as argmin of cost.
        if name == "pair":
            idx = np.where(pick(hat, idx) > TOL, idx, fb)
        step = pick(hat, idx)
        scale = pick(widths, idx) if name == "pair" else pick(data["scale"], idx)
        require(np.isfinite(step).all() and (scale > 0).all(), "invalid proposal")
        out[name] = np.column_stack((idx, step, scale))
    return out


PROPOSALS = ("cost8", "trajectory8", "pair", "fork_mean", "fork_5101", "fork_5102", "fork_5103")
RULES = ("raw", "low_V", "high_V", "half_scale", "absolute", "lower", "harm")


def parent_max(x):
    return x.reshape(len(x)//8, -1).max(1)


def quantile(x):
    n = len(x)
    k = math.ceil((n+1)*(1-CONFIG["alpha"]))
    require(n == CONFIG["cal_parents"] and k == 117, "calibration rank")
    return float(np.sort(x)[k-1])


def conformal_scores(candidate, fb, truth):
    idx, estimate, scale = candidate.T
    idx = idx.astype(int)
    actual = pick(truth, fb)-pick(truth, idx)
    normalized = estimate/scale
    return dict(absolute=parent_max(np.abs(estimate-actual)),
                lower=parent_max(np.maximum(0., (estimate-actual)/scale)),
                harm=parent_max(np.where(actual < -TOL, normalized, 0.)))


def calibrate(proposals, truth):
    out = {}
    for name in PROPOSALS:
        scores = conformal_scores(proposals[name], proposals["fb"], truth)
        out[name] = {k:quantile(v) for k, v in scores.items()}
    return out


def accept(rule, candidate, fb, V, high, thresholds):
    proposal, estimate, scale = candidate.T
    disagreement = proposal.astype(int) != fb
    gates = dict(raw=True, low_V=V <= high, high_V=V > high,
                 half_scale=estimate > CONFIG["confidence"]*scale,
                 absolute=estimate > thresholds["absolute"], lower=estimate/scale > thresholds["lower"],
                 harm=estimate/scale > thresholds["harm"])
    return disagreement & gates[rule]
