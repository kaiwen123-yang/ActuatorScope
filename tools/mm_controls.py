"""AS-009MN: refit on nine held branches. Confirmation targets are never loaded here."""
import argparse
import csv
import hashlib
import time

from flax import serialization
import jax
import numpy as np
import optax
from scipy.io import loadmat
from scipy.linalg import solve, toeplitz

import causal_kernel as ck
import matched_axis as m
from dense_controls import init, rollout
from freeze_matched import HOLD, save

BASE = ck.LOCAL / "mismatch"
DEST = BASE / "dense"
PRED = BASE / "pred"


def dataset(train):
    split = "train" if train else "confirm"
    data = loadmat(BASE / f"{split}_inputs.mat", variable_names=["past", "stress", "plan"])
    if train:
        data["q"] = loadmat(BASE / "train_labels.mat", variable_names=["q"])["q"]
    manifest = ck.OUT / "mismatch_manifest.csv"
    if train and not manifest.exists():
        manifest = BASE / "train_manifest.csv"
    with manifest.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    assert len(rows) == 768
    for i, row in enumerate(rows):
        assert int(row["local_column"]) == i+1
        for k in (("past", "stress", "plan", "q") if train else ("past", "stress", "plan")):
            src = data[k][:, i, :] if k in ("plan", "q") else data[k][:, :, i]
            assert ck.digest(src) == row[k+"_sha256"], (i, k)
    h = np.concatenate([data[k][-120:, :6].transpose(2, 0, 1) for k in ("past", "stress")])
    p = data["plan"].transpose(1, 2, 0)
    assert h.shape == (1536, 120, 6) and p.shape == (768, 9, 200)
    assert np.isfinite(h).all() and np.isfinite(p).all()
    if not train:
        return h.astype("f"), p
    y = data["q"].transpose(1, 2, 0)
    assert y.shape == p.shape and np.isfinite(y).all()
    return h.astype("f"), p[:, :, HOLD].astype("f"), y.astype("f")


def train(net):
    h, plans, target = dataset(True)
    _, base, stamps = m.drive(h[:, -9:], np.tile(plans, (2, 1, 1)))
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5, 1e-4, 20, m.STEPS, 5e-6), weight_decay=.0001))

    def loss(w, h, d, s, y, key):
        err = 100*(rollout(net, w, h, d, s, key) - y)
        return jax.numpy.mean(jax.numpy.sqrt(1.+err**2)-1.)

    @jax.jit
    def update(w, opt, batch, key):
        value, grad = jax.value_and_grad(loss)(w, *batch, key)
        delta, opt = tx.update(grad, opt, w)
        return optax.apply_updates(w, delta), opt, value, optax.global_norm(grad)

    for seed in m.SEEDS:
        folder = DEST / f"dense_{seed}"
        if folder.with_suffix(".msgpack").exists():
            raise FileExistsError(folder.name)
        w = init(net, seed)
        count = sum(a.size for a in jax.tree.leaves(w))
        print("train", seed, count, flush=True)
        state, rng = tx.init(w), np.random.default_rng(seed)
        start = time.monotonic()
        trace = []
        for step in range(m.STEPS):
            ix = rng.integers(len(h), size=m.BATCH)
            batch = h[ix], base[ix], stamps[ix], target[ix % len(target)]
            key = jax.random.fold_in(jax.random.key(seed+100), step)
            w, state, value, norm = update(w, state, batch, key)
            trace.append((value, norm))
            if step+1 in (1, 20, 100, 200, 300, m.STEPS):
                a, b = float(value), float(norm)
                assert np.isfinite(a+b)
                print(seed, step+1, round(a, 6), round(b, 6), round(time.monotonic()-start, 2), flush=True)
        values = np.asarray(jax.device_get(trace))
        assert np.isfinite(values).all() and values[:, 1].max() > 0
        data = serialization.to_bytes(w)
        folder.with_suffix(".msgpack").write_bytes(data)
        np.savez(folder.with_suffix(".npz"), trace=values, params=count,
                 sha=hashlib.sha256(data).hexdigest(), seconds=time.monotonic()-start)


def response_change(held, taps):
    # Sample 1 has not seen any new request. Sample 2 may react to command 0.
    change = np.zeros_like(held, dtype=float)
    for i, branches in enumerate(held):
        for k, u in enumerate(branches):
            change[i, k, 1:] = np.convolve(u - u[0], taps[i])[:199]
    return change


def identify_taps(p, y):
    # Demean across the nine plans separately at each instant. This cancels
    # the common free response and uses all contrasts, including asymmetric plans.
    distinct, inverse = np.unique(p.reshape(len(p), -1), axis=0, return_inverse=True)
    taps = np.empty((len(p), 199))
    for idx, sequence in enumerate(distinct):
        members = np.flatnonzero(inverse == idx)
        u = sequence.reshape(9, 200)
        x = np.vstack([toeplitz(np.r_[0., v[:-1]], np.zeros(199))
                       for v in u-u.mean(0)])
        part = y[members]
        centered = (part - part.mean(1, keepdims=True)).reshape(len(members), -1)
        taps[members] = solve(x.T@x+1e-5*np.eye(199), x.T@centered.T, assume_a="pos").T
    assert np.isfinite(taps).all()
    return taps


def fit_kernel():
    h, p, y = (a.astype(float) for a in dataset(True))
    assert np.array_equal(p, p[..., HOLD]) and np.all(p[:, :, 0] == p[:, :1, 0])
    taps = identify_taps(p, y)
    intercept = (y-response_change(p, taps)).mean(axis=1)
    anchor = np.tile(p[:, 0, 0], 2)
    design, orient = ck.design(h, anchor)
    targets = np.column_stack([(np.tile(intercept[:, 1:], (2, 1))-anchor[:, None])*orient[:, None],
                               np.tile(taps, (2, 1))])
    reg = ck.fit_kernel(design, targets)

    def kernel(history, nominal, held):
        assert np.array_equal(held, held[:, :, HOLD])
        anchor = held[:, 0, 0]
        assert np.all(held[:, :, 0] == anchor[:, None])
        design, sign = ck.design(history.astype(float), anchor)
        w = reg(design)
        path = np.column_stack([nominal[:, 0, 0], anchor[:, None]+sign[:, None]*w[:, :199]])
        target = path[:, None] + response_change(held, w[:, 199:])
        output = nominal.copy()
        state = np.zeros((*held.shape[:2], 2), "f")
        for t in m.START:
            stop = min(t+m.PERIOD, 200)
            basis = m.MAP[:stop-t]
            free = state @ basis[:, 0, :2].T
            influence = basis[:, 0, 2]
            desired = target[..., t:stop] - nominal[..., t:stop] - free
            u = np.clip((desired@influence)/(influence@influence), -.65, .65).astype("f")
            output[..., t:stop] += free + u[..., None]*influence
            state = state@basis[-1, :, :2].T + u[..., None]*basis[-1, :, 2]
        return output
    return kernel, ck.digest(design), ck.digest(targets)


def predict(net):
    template = init(net, 0)
    weights, logs = {}, {}
    for seed in m.SEEDS:
        folder = DEST / f"dense_{seed}"
        data = folder.with_suffix(".msgpack").read_bytes()
        with np.load(folder.with_suffix(".npz")) as record:
            assert str(record["sha"]) == hashlib.sha256(data).hexdigest()
            trace = record["trace"]
            assert trace.shape == (m.STEPS, 2) and np.isfinite(trace).all()
            logs[seed] = dict(model="na", seed=seed, params=int(record["params"]), steps=m.STEPS,
                              batch=m.BATCH, seconds=float(record["seconds"]),
                              initial_loss=float(trace[0, 0]), last_loss=float(trace[-1, 0]),
                              last50_mean=float(trace[-50:, 0].mean()),
                              max_preclip_norm=float(trace[:, 1].max()), sha256=str(record["sha"]))
        weights[seed] = serialization.from_bytes(template, data)
    kernel, x_sha, y_sha = fit_kernel()
    logs[0] = dict(model="kernel", seed=0, params="", steps="", batch="", seconds="",
                   initial_loss="", last_loss="", last50_mean="", max_preclip_norm="", sha256="")
    h, plan = dataset(False)
    held, nominal, stamps = m.drive(h[:, -9:], np.tile(plan, (2, 1, 1)))
    same = np.logical_and.accumulate(held == held[:, :1], axis=2)
    prefix = np.concatenate([np.ones_like(same[:, :, :1]), same[:, :, :-1]], axis=2)
    checks = np.arange(0, len(h), 16)
    changed = held[checks, ::-1].copy()
    changed[:, :, -1] += .2
    held2, nom2, st2 = m.drive(h[checks, -9:], changed)
    assert np.array_equal(held2, held[checks, ::-1])
    assert np.array_equal(nom2, nominal[checks, ::-1]) and np.array_equal(st2, stamps[checks, ::-1])
    forward = jax.jit(lambda w, hist, base, s: rollout(net, w, hist, base, s))
    output = []
    for seed in (0, *m.SEEDS):
        def run(hist, base, s, u):
            if seed == 0:
                return kernel(hist, base, u)
            return np.asarray(forward(weights[seed], hist, base, s))
        pred = np.concatenate([run(h[i:i+32], nominal[i:i+32], stamps[i:i+32], held[i:i+32])
                               for i in range(0, len(h), 32)])
        perm = run(h[checks], nom2, st2, held2)
        isolated = run(h[checks], nom2[:, :1], st2[:, :1], held2[:, :1])
        diffs = [np.max(np.abs(pred-pred[:, :1])[prefix]),
                 np.max(np.abs(perm-pred[checks, ::-1])),
                 np.max(np.abs(isolated-pred[checks, -1:]))]
        assert np.isfinite(pred).all() and max(diffs) < 1e-5, (seed, diffs)
        name = f"na_{seed}" if seed else "kernel_0"
        save(PRED, name, pred, plan)
        with np.load(PRED / (name+".npz")) as z:
            assert z["qhat"].shape == (2, 768, 9, 200)
            assert z["choice"].shape == (2, 768)
            cost = ck.rms(z["qhat"].astype(float)-plan[None, :, :1].astype(float))
            np.testing.assert_array_equal(z["choice"], cost.argmin(-1))
        output.append(dict(**logs[seed], train_parents=96, frames=120, branches=9,
                           design_sha256="" if seed else x_sha, target_sha256="" if seed else y_sha,
                           qhat_sha256=ck.digest(pred.reshape(2, 768, 9, 200)),
                           common_rad=float(diffs[0]), permuted_rad=float(diffs[1]),
                           isolated_rad=float(diffs[2])))
        print(name, diffs, flush=True)
    if (ck.OUT / "mm_controls.csv").is_file():
        old = ck.read_rows("mm_controls.csv")
        assert len(old) == len(output)
        assert all(all(k == "seconds" or a.get(k) == str(v) for k,v in b.items())
                   for a,b in zip(old, output)), "prediction receipt changed"
    else:
        ck.write_rows("mm_controls.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    assert jax.config.jax_default_matmul_precision == "highest" and jax.default_backend() == "gpu"
    DEST.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(exist_ok=True)
    net = m.official()
    print(jax.devices(), net, flush=True)
    if args.train:
        train(net)
    if args.predict:
        predict(net)


if __name__ == "__main__":
    main()
