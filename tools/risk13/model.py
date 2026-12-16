"""History-conditioned absolute regret and simultaneous one-sided calibration."""
import argparse
import time
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, json_read, pin, require, save_npz, write
from tools.risk12.lock import Forest
from .evidence import HERE, ROOT, ROOT_R, load_visible


VARIANTS = ("full", "no_D9", "no_ARX")
CONFIG = dict(models=VARIANTS, seed=13121672, trees=96, leaf=24, max_features=.8,
              alpha=.1, rank=117, margin=5., gain_cap=.6, boot_seed=111217,
              scale_floor=.1, scale_slope=.1, criterion="ln(1 + RMS regret in mrad)",
              R_root=ROOT_R, R_parents=512, common_tolerance=1e-8)
SLICES = dict(cost8=slice(0, 8), GN4=slice(8, 12), D9=slice(12, 21))
BASELINES = ("anchor", "G0", "cost8", "P12harm", "GN4", "D9", "cap060")


def groups(x):
    for name, which in SLICES.items():
        costs, e, delta = (x[k][:, which] for k in ("cost", "score", "branch"))
        w = 1/(1+10*e)
        w /= w.sum(1, keepdims=True)
        expected = np.einsum("nk,nkj->nj", w, costs)
        yield name, costs, e, delta, w, expected


def controls(x, prior_cutoff):
    """All secondary control choices are computed from the pre-decision evidence."""
    g0 = x["cost"][:, 0].argmin(1)
    out = dict(anchor=np.zeros(len(g0), int), G0=g0)
    for name, costs, e, delta, w, expected in groups(x):
        a = expected.argmin(1)
        out[name] = a
        if name == "GN4":
            out["cap060"] = np.where(x["gain"] <= CONFIG["gain_cap"], expected, np.inf).argmin(1)
        if name == "cost8":
            ix = np.arange(len(a))
            paired = costs[ix, :, g0]-costs[ix, :, a]
            gain = (w*paired).sum(1)
            scale = .075 + np.sqrt((w*(paired-gain[:, None])**2).sum(1)) + .1*np.abs(gain)
            out["P12harm"] = np.where((gain/scale) > prior_cutoff, a, g0)
            out["V"] = np.maximum(0., expected.min(1) - (w*costs.min(2)).sum(1))
    return out


def design(x, variant):
    """The learner gets no task ID, firmware ID, true parameters or future feedback."""
    require(variant in VARIANTS, "unknown ablation")
    z = x["cost"][:, 0]
    features = [x["gain"], z, z-z.min(1, keepdims=True)]
    summaries, relative = [], []
    for name, c, e, distance, w, average in groups(x):
        if name == "D9" and variant == "no_D9":
            continue
        gap = c-c.min(2, keepdims=True)
        if name != "cost8":
            relative.append(gap)
        mean_regret = np.einsum("nk,nkj->nj", w, gap)
        features += [average, average-average.min(1, keepdims=True), mean_regret,
                     gap.min(1), gap.max(1), gap.std(1), c.std(1), c.max(1),
                     (gap <= CONFIG["common_tolerance"]).mean(1),
                     distance.mean(1), distance.max(1)]
        summaries.extend([e.min(1), e.max(1), (w*e).sum(1), (w*w).sum(1)])
    if variant != "no_ARX":
        summaries.extend(x["arx"].T)
    features.extend(np.broadcast_to(s[:, None], z.shape) for s in summaries)
    return np.stack(features, axis=-1), np.concatenate(relative, axis=1).std(axis=1)


def stop_if_changed(work):
    lock = json_read(work/"model.lock")
    require(lock["exit"] == 0 and lock["input"] == digest(work/"input.lock"), "input lock")
    require(all(digest(HERE/name) == value for name, value in lock["code"].items()), "source drift")
    require(all(digest(work/name) == value for name, value in lock["outputs"].items()), "weight drift")
    return lock


def predict(model, x, variant):
    feat, scatter = design(x, variant)
    value = np.expm1(model.predict(feat.reshape(-1, feat.shape[-1]))).reshape(feat.shape[:2])
    size = CONFIG["scale_floor"] + value + CONFIG["scale_slope"]*scatter
    require(np.isfinite(value).all() and value.min() >= 0 and size.min() > 0, "invalid estimates")
    return value, size


def fit(work):
    """Only the P11 train fold is read here. No validation-based tuning."""
    from sklearn import __version__
    from sklearn.ensemble import ExtraTreesRegressor
    tag = work/"model.lock"
    if tag.exists():
        stop_if_changed(work)
        print("reused models", digest(tag), flush=True)
        return
    x = load_visible(work, "train")
    truth = load_visible(work, "train", labels=True)["J"]
    require(truth.shape == (4096, 7), "training denominator")
    target = np.log1p(truth-truth.min(1, keepdims=True)).ravel()
    receipt = json_read(ROOT/"results/p12_risk_receipt.json")
    outputs = {}
    for variant in VARIANTS:
        design_matrix, _ = design(x, variant)
        z = design_matrix.reshape(-1, design_matrix.shape[-1])
        estimator = ExtraTreesRegressor(n_estimators=CONFIG["trees"], min_samples_leaf=CONFIG["leaf"],
                                        max_features=CONFIG["max_features"], random_state=CONFIG["seed"],
                                        n_jobs=1)
        estimator.fit(z, target)
        forest = Forest.from_model(estimator)
        path = work/f"{variant}.npz"
        save_npz(path, **forest.state)
        np.testing.assert_array_equal(forest.predict(z), estimator.predict(z))
        outputs[path.name] = digest(path)
        write(work/"fit.heartbeat", dict(variant=variant, clock=time.time(), trees=CONFIG["trees"]))
        print("trained", variant, z.shape, flush=True)
    code = {name:digest(HERE/name) for name in ("evidence.py", "model.py")}
    protocol = dict(config=CONFIG, input=digest(work/"input.lock"), sklearn=__version__,
                    numpy=np.__version__, code=code, training=digest(work/"train"/"set.done"),
                    p12_cutoff=receipt["policy"]["thresholds"]["cost8"]["harm"],
                    prior_policy=receipt["policy_sha"], outputs=outputs, exit=0)
    print("model lock", pin(tag, protocol), flush=True)


def restore(work):
    lock = stop_if_changed(work)
    result = {}
    for variant in VARIANTS:
        with np.load(work/f"{variant}.npz", allow_pickle=False) as z:
            result[variant] = Forest(dict(z))
    return result, lock


def freeze_forecasts(work, splits):
    forests, meta = restore(work)
    for split in splits:
        name = work/split
        path = name/"prediction.npz"
        marker = name/"prediction.done"
        config = dict(model=digest(work/"model.lock"), source=digest(name/"set.done"))
        if split == "R":
            config["policy"] = check_lock(work)
            for part in json_read(name/"set.done")["blocks"]:
                require(part["config"]["policy"] == config["policy"], "R block predates policy")
        if not marker.exists():
            # The caller receives no target arrays here.
            x = load_visible(work, split)
            values = controls(x, meta["p12_cutoff"])
            values["world_choice"] = x["cost"].argmin(2)
            values["gain"] = x["gain"]
            for variant, forest in forests.items():
                values[variant+"_point"], values[variant+"_scale"] = predict(forest, x, variant)
            save_npz(path, **values)
            pin(marker, dict(config=config, output=digest(path), exit=0))
        require(json_read(marker) == dict(config=config, output=digest(path), exit=0), "changed predictions")
        print("forecast", split, digest(path), flush=True)


def forecast(work, split):
    name = work/split
    marker = json_read(name/"prediction.done")
    path = name/"prediction.npz"
    require(marker["exit"] == 0 and marker["output"] == digest(path) and
            marker["config"]["model"] == digest(work/"model.lock"), "bad forecasts")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def quantiles(p, j):
    require(j.shape == (1024, 7), "calibration denominator")
    regret = j-j.min(1, keepdims=True)
    out = {}
    for variant in VARIANTS:
        g = (regret-p[variant+"_point"])/p[variant+"_scale"]
        scores = g.reshape(128, 56).max(1)
        rank = int(np.ceil((len(scores)+1)*(1-CONFIG["alpha"])))
        require(rank == CONFIG["rank"] <= len(scores), "order statistic")
        out[variant] = max(0., float(np.sort(scores)[rank-1]))
    return out


def freeze(work):
    split_names = ("calibration", "validation", "Q")
    freeze_forecasts(work, split_names)
    forecasts = {s:digest(work/s/"prediction.done") for s in split_names}
    p = forecast(work, "calibration")
    j = load_visible(work, "calibration", labels=True)["J"]
    config = dict(model=digest(work/"model.lock"), forecasts=forecasts, R_root=ROOT_R, n=512,
                  scoring=digest(HERE/"policy.py"), q=quantiles(p, j))
    print("policy lock", pin(work/"policy.lock", config), config["q"], flush=True)


def check_lock(work):
    cfg = json_read(work/"policy.lock")
    stop_if_changed(work)
    require(cfg["model"] == digest(work/"model.lock") and cfg["scoring"] == digest(HERE/"policy.py")
            and all(digest(work/s/"prediction.done") == h for s, h in cfg["forecasts"].items()),
            "changed policy")
    return digest(work/"policy.lock")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "freeze", "predict_R"))
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    if args.phase == "fit":
        fit(args.work)
    elif args.phase == "freeze":
        freeze(args.work)
    else:
        check_lock(args.work)
        freeze_forecasts(args.work, ["R"])
