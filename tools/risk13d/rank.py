"""Fit a response-only ranker, then learn a common scale without in-sample scores."""
import argparse
import time
from pathlib import Path

import numpy as np

from tools.risk12.core import digest, json_read, pin, require, save_npz, write, array_sha
from tools.risk12.lock import Forest
from tools.risk13 import model as base
from tools.risk13.evidence import load_visible
from .prepare import HERE, S_ROOT, load


CFG = dict(seed=13121673, folds=5, trees=96, leaf=20, max_features=.65, stream=S_ROOT,
           parents=256, proposals=1, rank=117, alpha=.1, bootstrap=111217, tol=1.e-8)


def train(z, y, seed):
    from sklearn.ensemble import ExtraTreesRegressor
    x = z.reshape(-1, z.shape[-1])
    reg = ExtraTreesRegressor(n_estimators=CFG["trees"], min_samples_leaf=CFG["leaf"],
                              n_jobs=2, max_features=CFG["max_features"], random_state=seed)
    reg.fit(x, y.ravel())
    forest = Forest.from_model(reg)
    reg.n_jobs = 1
    np.testing.assert_array_equal(forest.predict(x[:512]), reg.predict(x[:512]))
    return forest


def readout(model, x):
    return np.expm1(model.predict(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2]))


def fusion(h, independent, estimate):
    old, _ = base.design(h, "full")
    return np.concatenate([old, independent["direct"], estimate[..., None],
                           (estimate-estimate.min(1, keepdims=True))[..., None]], axis=2)


def fit(prior, work):
    from sklearn import __version__
    tag = work/"models.lock"
    if tag.exists():
        read_models(work)
        print("REUSE", digest(tag))
        return
    x = load(work, "train")
    h = load_visible(prior, "train")
    truth = load_visible(prior, "train", labels=True)["J"]
    y = np.log1p(truth-truth.min(1, keepdims=True))
    require(y.shape == (4096, 7), "training fold")
    indices = np.random.default_rng(CFG["seed"]).permutation(512).repeat(8) % CFG["folds"]
    features = x["direct"]
    oof = np.full(y.shape, np.nan)
    for k in range(CFG["folds"]):
        test = indices == k
        path = work/f"fold{k}.npz"
        stamp = path.with_suffix(".done")
        config = dict(fold=k, code=digest(Path(__file__)), x=array_sha(features), y=array_sha(y))
        if not stamp.exists():
            direct = train(features[~test], y[~test], CFG["seed"]+k+1)
            save_npz(path, values=readout(direct, features[test]))
            pin(stamp, dict(config=config, output=digest(path), exit=0))
        require(json_read(stamp) == dict(config=config, output=digest(path), exit=0), "OOF signature")
        with np.load(path, allow_pickle=False) as d:
            oof[test] = d["values"]
        write(work/"training.heartbeat", dict(fold=k, time=time.time()))
        print("OOF", k, int(test.sum()), flush=True)
    require(np.isfinite(oof).all(), "incomplete OOF")
    fused = fusion(h, x, oof)
    models = {}
    for name, z, seed in (("direct", features, CFG["seed"]), ("fused", fused, CFG["seed"]+6)):
        reg = train(z, y, seed)
        dest = work/(name+".npz")
        save_npz(dest, **reg.state)
        models[dest.name] = digest(dest)
        print("fit", name, z.shape, models[dest.name], flush=True)
    config = dict(settings=CFG, sklearn=__version__, numpy=np.__version__,
                  features=digest(work/"inputs.lock"), code=digest(Path(__file__)),
                  prior=digest(prior/"model.lock"), oof_sha=array_sha(oof), train_sha=array_sha(truth),
                  models=models)
    print("models", pin(tag, config))


def read_models(work):
    meta = json_read(work/"models.lock")
    require(meta["features"] == digest(work/"inputs.lock") and
            meta["code"] == digest(Path(__file__)), "different implementation")
    results = {}
    for f, h in meta["models"].items():
        require(digest(work/f) == h, "invalid tree state")
        with np.load(work/f, allow_pickle=False) as z:
            results[Path(f).stem] = Forest(dict(z))
    return results


def predict(work, prior, split):
    models = read_models(work)
    require(json_read(work/"models.lock")["prior"] == digest(prior/"model.lock"), "wrong prior")
    x = load(work, split)
    if split == "S":
        h = load(work, split, "_base")
        prior_forests, prior_meta = base.restore(prior)
        prior_choice = base.controls(h, prior_meta["p12_cutoff"])
        old = base.predict(prior_forests["full"], h, "full")[0]
    else:
        h = load_visible(prior, split)
        prior_choice = base.forecast(prior, split)
        old = prior_choice["full_point"]
    direct = readout(models["direct"], x["direct"])
    fused = readout(models["fused"], fusion(h, x, direct))
    # No vote counts enter direct, which can only see the command and reduced bank.
    votes = np.stack([(h["cost"].argmin(2)==k).sum(1) for k in range(7)], axis=1)
    output = dict(direct=direct, fused=fused, kernel=x["kernel"], vote=votes.astype("u1"),
                  first=prior_choice["G0"], cost8=prior_choice["cost8"], gn=prior_choice["GN4"],
                  prior=old, gain=h["gain"])
    require(all(np.isfinite(v).all() for v in output.values()), "divergent scores")
    return output


def forecast(work, prior, split):
    folder = work/split
    dest = folder/"prediction.npz"
    stamp = folder/"prediction.done"
    config = dict(models=digest(work/"models.lock"), inputs=digest(folder/"set.done"))
    if split == "S":
        config["policy"] = lock_check(work)
        require(json_read(folder/"set.done")["policy"] == config["policy"], "unregistered new data")
    if not stamp.exists():
        save_npz(dest, **predict(work, prior, split))
        pin(stamp, dict(config=config, prediction=digest(dest), exit=0))
    require(json_read(stamp) == dict(config=config, prediction=digest(dest), exit=0), "bad prediction")
    print("predictions", split, digest(dest), flush=True)
    with np.load(dest, allow_pickle=False) as d:
        return dict(d)


def lock_check(work):
    tag = work/"choice.lock"
    root = json_read(tag)
    require(root["models"] == digest(work/"models.lock") and
            root["rules"] == digest(HERE/"decision.py") and root["new_root"] == S_ROOT
            and root["generator"] == digest(HERE/"prepare.py"), "unlocked decision")
    require(all(digest(work/s/"prediction.done") == h for s, h in root["forecasts"].items()),
            "different old forecast")
    return digest(tag)


def freeze(work, prior):
    from .decision import calibrate
    before = ("calibration", "validation", "Q", "R")
    predictions = {split:forecast(work, prior, split) for split in before}
    # Only the previously assigned P11 calibration parents determine the threshold.
    cal = load_visible(prior, "calibration", labels=True)["J"]
    thresholds = calibrate(predictions["calibration"], cal)
    cfg = dict(new_root=S_ROOT, new_count=256, models=digest(work/"models.lock"),
               generator=digest(HERE/"prepare.py"), rules=digest(HERE/"decision.py"),
               cutoffs=thresholds,
               forecasts={split:digest(work/split/"prediction.done") for split in before})
    print("locked", pin(work/"choice.lock", cfg), "thresholds", thresholds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "freeze", "predict_S"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.prior, args.work)
    elif args.phase == "freeze":
        freeze(args.work, args.prior)
    else:
        forecast(args.work, args.prior, "S")
