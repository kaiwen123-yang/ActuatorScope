"""Freeze P12Q models, decisions and thresholds before generating new parents."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .core import (CONFIG, PARENTS, PROPOSALS, SEEDS, array_sha, bank, calibrate,
                   choose, digest, fit, json_read, pin, require, rms, save_npz, write)

HERE = Path(__file__).resolve().parent
UPSTREAM = "e4ac7c1ad1ec773da45b971dcafc02db9f72e0e81ad642ccf0f2c47750621cfc"


class Forest:
    """Portable numeric representation for the two fitted tree ensembles."""
    def __init__(self, state):
        self.state = state

    @staticmethod
    def from_model(model):
        arrays = dict()
        for i, est in enumerate(model.estimators_):
            tree = est.tree_
            arrays[str(i)] = np.column_stack((tree.children_left, tree.children_right,
                                               tree.feature, tree.threshold, tree.value.ravel()))
        return Forest(arrays)

    def predict(self, features):
        x = features.astype(np.float32)
        pred = np.zeros(len(x))
        for tree in self.state.values():
            nodes = np.zeros(len(x), int)
            while True:
                take = np.flatnonzero(tree[nodes, 0] >= 0)
                if not len(take):
                    break
                z = tree[nodes[take]]
                side = x[take, z[:, 2].astype(int)] > z[:, 3]
                nodes[take] = np.where(side, z[:, 1], z[:, 0]).astype(int)
            pred += tree[nodes, 4]
        return pred/len(self.state)


def restore(work):
    m = json_read(work/"fit.done")
    require(m["exit"] == 0 and all(digest(work/f) == h for f, h in m["files"].items()),
            "training checkpoint")
    forests = []
    for key in ("point", "radius"):
        with np.load(work/(key+".npz"), allow_pickle=False) as z:
            forests.append(Forest(dict(z)))
    return (*forests, m["training"])


def proposal_key(work):
    m = json_read(work/"proposals.done")
    require(m["exit"] == 0 and all(digest(work/f) == h for f, h in m["files"].items()),
            "proposal signature")
    return digest(work/"proposals.done")


def locked(work):
    s = json_read(work/"policy.lock")
    require(s["proposals"] == proposal_key(work) and s["fit"] == digest(work/"fit.done"),
            "out-of-date policy")
    require(s["protocol"] == digest(work/"protocol.json"), "changed protocol")
    protocol = json_read(work/"protocol.json")
    for name, h in protocol["code"].items():
        require(digest(HERE/name) == h, "source changed: "+name)
    return s


def data(work, source, split):
    root = source/"family"
    with np.load(root/f"{split}.npz", allow_pickle=False) as z:
        lo, hi = PARENTS[split]
        require(np.array_equal(z["parent"], np.repeat(np.arange(lo, hi), 8)), "wrong fold")
        ref = z["ref"].astype(float)*1000
    with np.load(root/f"{split}_physics.npz", allow_pickle=False) as z:
        raw = z["base"]
        np.testing.assert_array_equal(raw[:, 0], z["G0"])
        features = bank(raw, z["score"], ref)
    return features, ref


def truth(source, split):
    require(split in PARENTS, "outside the registered development splits")
    with np.load(source/"family"/(split+".npz"), allow_pickle=False) as z:
        return rms(1000*z["labels"] - 1000*z["ref"][:, None])


def neural(source, split, lock, reference):
    costs = []
    for seed in SEEDS:
        row = next(x for x in lock["models"] if x["model"] == "fork" and x["seed"] == seed)
        run = source/"train"/f"fork_{seed}_20000"
        require(digest(run/"best.pt") == row["weights_sha"], "changed weights")
        path = run/"validation.npz" if split == "validation" else source/"train"/"score_20000"/f"fork_{seed}.npz"
        with np.load(path, allow_pickle=False) as z:
            if split == "validation":
                require(digest(path) == row["validation_sha"], "validation forecast")
            else:
                require(array_sha(z["y"], z["ra"], z["rd"]) == row["calibration_sha"],
                        "calibration forecast")
            costs.append(rms(z["y"].astype(float)-reference[:, None]))
    return costs


def protocol(source, work):
    path = source/"train"/"score_20000"/"lock.json"
    require(digest(path) == UPSTREAM, "unexpected P11W source")
    lock = json_read(path)
    require(lock["fallback"] == "G0", "incompatible fallback")
    inputs = {}
    for name in PARENTS:
        stem = source/"family"/name
        raw = digest(stem.with_suffix(".npz"))
        phys = digest(stem.with_name(name+"_physics.npz"))
        require(raw == json_read(stem.with_suffix(".done"))["output_sha256"], "response hash")
        tape = json_read(stem.with_name(name+"_physics.done"))
        require(phys == tape["output"] and raw == tape["data"], "bank hash")
        if name != "train":
            require(lock["sources"][name+".npz"] == raw and lock["sources"][name+"_physics.npz"] == phys,
                    "prior development manifest")
        inputs[name] = [raw, phys]
    code = {p:digest(HERE/p) for p in ("core.py", "lock.py", "repeat.py")}
    frozen = pin(work/"protocol.json", dict(inputs=inputs, upstream=UPSTREAM, design=CONFIG, code=code))
    return frozen, lock


def run(source, work):
    work.mkdir(parents=True, exist_ok=True)
    frozen, old = protocol(source, work)
    if not (work/"fit.done").exists():
        from sklearn import __version__
        x, _ = data(work, source, "train")
        y = truth(source, "train")
        print("fitting on", len(y)//8, "parents", flush=True)
        point, radius, report = fit(x, y)
        print("OOF", report, flush=True)
        files = {}
        for key, model in (("point", point), ("radius", radius)):
            forest = Forest.from_model(model)
            path = work/f"{key}.npz"
            save_npz(path, **forest.state)
            check = x["X"].reshape(-1, x["X"].shape[-1])
            np.testing.assert_array_equal(forest.predict(check), model.predict(check))
            files[path.name] = digest(path)
        pin(work/"fit.done", dict(protocol=frozen, training=report, files=files, exit=0,
                                  sklearn=__version__, numpy=np.__version__))
        del x, y, point, radius
    require(json_read(work/"fit.done")["protocol"] == frozen, "training inputs")
    models = restore(work)
    if not (work/"proposals.done").exists():
        files = {}
        for split in ("validation", "calibration"):
            x, ref = data(work, source, split)
            p = choose(x, models, neural(source, split, old, ref))
            path = work/f"{split}_visible.npz"
            save_npz(path, **p)
            files[path.name] = digest(path)
            print("frozen proposals", split, files[path.name], flush=True)
            write(work/"heartbeat", dict(phase=split, time=time.time()))
        pin(work/"proposals.done", dict(protocol=frozen, files=files, exit=0))
    key = proposal_key(work)
    # Only calibration labels can determine the quantiles, after forecasts are frozen.
    with np.load(work/"calibration_visible.npz", allow_pickle=False) as p:
        thresholds = calibrate(dict(p), truth(source, "calibration"))
    policy = dict(protocol=frozen, fit=digest(work/"fit.done"), proposals=key,
                  high=models[2]["high"], thresholds=thresholds, rank=117, fallback="G0")
    print("locked", pin(work/"policy.lock", policy), flush=True)
    locked(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.work)
