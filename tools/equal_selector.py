"""AS-010OE. Supplement only. Learn probe losses from simulation training groups.
The policy receives only a 68 x 6 prefix. The calibration stage is called
only after saving the four policies' choices. No task outcomes are read.
"""
import argparse
import csv
from hashlib import sha256

import jax
import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.spatial.distance import cdist

import causal_kernel as ck
from orth_active import BASE, fit, information, calibrate


def train_data():
    raw = loadmat(BASE/"train_equal.mat", variable_names=["plan", "past", "stress"])
    # The training-only ledger is produced before the confirmation fold.
    with (ck.LOCAL/"mismatch/train_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        train = list(csv.DictReader(f))
    probes = [r for r in ck.read_rows("equal_manifest.csv") if r["split"] == "train"]
    assert len(train) == 768 and len(probes) == 192
    mu = np.empty(192)
    for i, r in enumerate(probes):
        group = train[4*i:4*i+4]
        assert int(r["local_column"]) == i+1
        assert all(a["split"] == "train" and a["parent_id"] == r["parent_id"]
                   and a["source"] == r["source"] for a in group)
        assert r["source"] in ("base", "offset")
        values = {float(a["friction_scale"]) for a in group}
        assert len(values) == 1
        mu[i] = values.pop()
        assert ck.digest(raw["plan"]) == r["plan_sha256"]
        for key in ("past", "stress"):
            assert ck.digest(raw[key][:, :, i, :]) == r[key+"_sha256"]
    data = np.stack([raw[k][:, :6].transpose(2, 3, 0, 1) for k in ("past", "stress")])
    assert data.shape == (2, 192, 4, 240, 6)
    assert np.all(data[..., 0] == raw["plan"].T)
    assert np.all(data[:, :, :, :68] == data[:, :, :1, :68])
    return data, raw["plan"].T.copy(), mu


def prefix_only(plan):
    # MAT v7 compression requires decompressing one variable. Immediately
    # isolate a copy of the shared prefix. Never examine any suffix here.
    source = BASE/"confirm_equal.mat"
    np.testing.assert_array_equal(loadmat(source, variable_names=["plan"])["plan"].T, plan)
    prefix = np.stack([loadmat(source, variable_names=[k])[k][:68, :6, :, 0].transpose(2, 0, 1).copy()
                       for k in ("past", "stress")])
    assert prefix.shape == (2, 384, 68, 6)
    return prefix


def observed(ids, prefix, plans):
    # This adapter alone dereferences a post-selection response. It never
    # exposes any other candidate to the downstream estimator.
    source = BASE/"confirm_equal.mat"
    chosen = []
    for i, k in enumerate(("past", "stress")):
        traces = loadmat(source, variable_names=[k])[k].transpose(2, 3, 0, 1)
        chosen.append(traces[np.arange(384), ids[i], :, :6].copy())
        del traces
    selected = np.stack(chosen)
    np.testing.assert_array_equal(selected[:, :, :68], prefix)
    np.testing.assert_array_equal(selected[..., 0], plans[ids])
    return selected


def batches(fn, values):
    assert len(values) % 96 == 0
    parts = [np.asarray(fn(v)) for v in np.split(values, len(values)//96)]
    result = np.concatenate(parts)
    assert np.isfinite(result).all()
    return result


def ridge(features, losses):
    # No confirmation statistics or hyperparameter search.
    center = features.mean(0)
    scale = features.std(0, ddof=1).clip(1e-6)
    x = (features-center)/scale

    def kernel(z):
        return np.exp(-cdist(z, x, "sqeuclidean")/(2*x.shape[1]))

    relative = losses-losses.mean(1, keepdims=True)
    mean = relative.mean(0)
    weights = solve(kernel(x)+np.eye(len(x)), relative-mean, assume_a="pos")

    def predict(z):
        return mean+kernel((z-center)/scale) @ weights

    return predict


def save_or_check(path, fields):
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            assert set(fields) == set(old.files)
            for k, v in fields.items():
                np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(path, **fields)


def compare_snapshot(out):
    """Measure process-to-process drift without changing the original run."""
    report = ck.read_rows("equal_selection.csv")
    assert len(report) == 32
    with np.load(BASE/"equal_selected.npz", allow_pickle=False) as saved:
        assert set(out) == set(saved.files)
        for field, estimate in out.items():
            if field.endswith("_ids"):
                np.testing.assert_array_equal(saved[field], estimate)
                continue
            old = saved[field]
            for i, view in enumerate(ck.VIEWS):
                rows = [r for r in report if r["policy"] == field and r["view"] == view]
                assert len(rows) == 4 and all(ck.digest(old[i]) == r["estimate_sha"] for r in rows)
                ids = out[field+"_ids"][i]
                digest = sha256(ids.astype("<i4").tobytes()).hexdigest()
                assert all(digest == r["choice_sha"] for r in rows)
                counts = np.bincount(ids, minlength=4)
                assert all(int(r["count"]) == counts[int(r["probe"])] for r in rows)
            error = np.abs(old.astype(float)-estimate)
            print(field, "different", np.count_nonzero(error), "of", error.size,
                  "maximum absolute differences by field", error.max((0, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="verify frozen decisions and report calibration drift without writing")
    args = parser.parse_args()
    init = jax.jit(jax.vmap(fit))
    estimate = jax.jit(jax.vmap(lambda h: calibrate(h)[0]))
    fisher = jax.jit(jax.vmap(jax.vmap(information, in_axes=(None, 0)), in_axes=(0, None)))
    train, plan, true_mu = train_data()
    x = batches(init, train[:, :, 0, :68].reshape(-1, 68, 6)).astype(float)
    complete = batches(estimate, train.reshape(-1, 240, 6)).reshape(2, 192, 4, 6)
    losses = np.abs(1.+.2*complete[..., 1].astype(float)-true_mu[None, :, None])
    fixed = int(losses.mean((0, 1)).argmin())
    policy = ridge(x, losses.reshape(-1, 4))

    # All four decisions are fixed before calling observed().
    prefix = prefix_only(plan)
    z = batches(init, prefix.reshape(-1, 68, 6))
    value = policy(z.astype(float))
    assert np.isfinite(value).all()
    info = batches(lambda a: fisher(a, plan), z)
    rng = np.random.default_rng(854102)
    random = np.tile(rng.permutation(np.tile(np.arange(4), 12)).repeat(8), (2, 1))
    decisions = dict(active=value.argmin(1).reshape(2, 384),
                     fixed=np.full((2, 384), fixed), random=random,
                     info=info.argmax(1).reshape(2, 384))
    ids = {method+"_ids": a.astype(np.int32) for method, a in decisions.items()}
    if args.compare:
        # Report decision drift separately. Even when an argmin changes,
        # no alternate confirmation suffix is accessed during replay.
        with np.load(BASE/"equal_ids.npz", allow_pickle=False) as original:
            assert set(original.files) == set(ids)
            for key, new in ids.items():
                initial = original[key]
                print(key, "ID flips by view", np.sum(initial != new, axis=1), flush=True)
                ids[key] = initial
    else:
        save_or_check(BASE/"equal_ids.npz", ids)
    print("Frozen choices, training fixed ID", fixed, flush=True)
    logs, out = [], dict(ids)
    for method in decisions:
        index = ids[method+"_ids"]
        selected = observed(index, prefix, plan)
        z = batches(estimate, selected.reshape(-1, 240, 6)).reshape(2, 384, 6)
        out[method] = z
        for i, view in enumerate(ck.VIEWS):
            counts = np.bincount(index[i], minlength=4)
            print(method, view, counts, flush=True)
            for k, count in enumerate(counts):
                logs.append(dict(policy=method, view=view, probe=k, count=int(count), groups=384,
                                 choice_sha=sha256(index[i].astype("<i4").tobytes()).hexdigest(),
                                 estimate_sha=ck.digest(z[i])))
    if args.compare:
        compare_snapshot(out)
    else:
        save_or_check(BASE/"equal_selected.npz", out)
        ck.write_rows("equal_selection.csv", logs)


if __name__ == "__main__":
    main()
