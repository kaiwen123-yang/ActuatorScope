"""AS-009ON. Frozen controls on the orthogonal development inputs. No confirmation targets."""
import argparse
import hashlib
import time

from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax
from scipy.io import loadmat

import causal_kernel as ck
import dense_controls as dense
import matched_axis as m
import mm_controls as mm
import mm_freeze as frozen
import mm_physics as dyn
import mm_train as tr
from freeze_matched import HOLD
from orth_loss import decision

BASE = ck.LOCAL / "orth"
WEIGHTS = BASE / "controls"
STEPS, BATCH, SEEDS = m.STEPS, m.BATCH, m.SEEDS


def weight(model, seed):
    if model == "old":
        stem = tr.WEIGHTS / f"full_{seed}"
        expected = next(r["weights_sha"] for r in ck.read_rows("mm_training.csv")
                        if r["model"] == "full" and int(r["seed"]) == seed)
    elif model == "na":
        stem = mm.DEST / f"dense_{seed}"
        expected = next(r["sha256"] for r in ck.read_rows("mm_controls.csv")
                        if r["model"] == "na" and int(r["seed"]) == seed)
    else:
        assert model == "na_dec"
        stem = WEIGHTS / f"na_dec_{seed}"
        expected = None
        if (ck.OUT / "orth_controls_training.csv").exists():
            expected = next(r["weights_sha256"] for r in ck.read_rows("orth_controls_training.csv")
                            if r["model"] == "na_dec" and int(r["seed"]) == seed)
    blob = stem.with_suffix(".msgpack").read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as meta:
        assert str(meta["sha"]) == sha and expected in (None, sha)
        trace = meta["trace"]
        assert trace.shape == (STEPS, 2) and np.isfinite(trace).all()
        record = dict(params=int(meta["params"]), updates=STEPS, batch=BATCH,
                      loss_first=float(trace[0, 0]), loss_last=float(trace[-1, 0]),
                      loss_last50=float(trace[-50:, 0].mean()), max_preclip=float(trace[:, 1].max()),
                      weights_sha256=sha)
    return blob, record


def reconstruct_kernel():
    predict, x, y = mm.fit_kernel()
    expected = next(r for r in ck.read_rows("mm_controls.csv") if r["model"] == "kernel")
    assert (x, y) == (expected["design_sha256"], expected["target_sha256"])
    return predict


def read_inputs():
    data = loadmat(BASE / "confirm_inputs.mat", variable_names=["past", "stress", "plan"])
    rows = ck.read_rows("orth_manifest.csv")
    assert len(rows) == 1536
    for i, row in enumerate(rows):
        assert int(row["local_column"]) == i+1
        for k in ("past", "stress", "plan"):
            a = data[k][:, i, :] if k == "plan" else data[k][:, :, i]
            assert ck.digest(a) == row[k+"_sha256"]
    h = np.concatenate([data[k][-120:, :6].transpose(2, 0, 1) for k in ("past", "stress")])
    plan = data["plan"].transpose(1, 2, 0)
    assert h.shape == (3072, 120, 6) and plan.shape == (1536, 9, 200)
    return h.astype("f"), plan


def publish(file, rows):
    if (ck.OUT / file).exists():
        previous = ck.read_rows(file)
        assert len(rows) == len(previous)
        for old, values in zip(previous, rows):
            assert all(old[key] == str(value) for key, value in values.items()), file
    else:
        ck.write_rows(file, rows)


def train(net):
    h, plans, target = mm.dataset(True)
    raw = loadmat(mm.BASE / "train_inputs.mat", variable_names=["plan"])["plan"]
    reference = raw[:, :, 0].T.astype("f")
    assert np.array_equal(reference[:, HOLD], plans[:, 0])
    _, base, stamps = m.drive(h[:, -9:], np.tile(plans, (2, 1, 1)))
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5, 1e-4, 20, STEPS, 5e-6), weight_decay=.0001))

    def loss(w, h, d, s, y, goal, key):
        pred = dense.rollout(net, w, h, d, s, key)
        err = 100*(pred-y)
        point = j.mean(j.sqrt(1.+err**2)-1.)
        return point + .20*decision(pred, y, goal)

    @jax.jit
    def update(w, opt, batch, key):
        value, grad = jax.value_and_grad(loss)(w, *batch, key)
        delta, opt = tx.update(grad, opt, w)
        return optax.apply_updates(w, delta), opt, value, optax.global_norm(grad)

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        stem = WEIGHTS / f"na_dec_{seed}"
        if not stem.with_suffix(".msgpack").is_file():
            w = dense.init(net, seed)
            count = sum(a.size for a in jax.tree.leaves(w))
            state, rng = tx.init(w), np.random.default_rng(seed)
            started = time.monotonic()
            trace = []
            for step in range(STEPS):
                ix = rng.integers(len(h), size=BATCH)
                yid = ix % len(target)
                batch = h[ix], base[ix], stamps[ix], target[yid], reference[yid]
                key = jax.random.fold_in(jax.random.key(seed+100), step)
                w, state, value, norm = update(w, state, batch, key)
                trace.append((value, norm))
                if step+1 in (1, 20, 100, 200, 300, STEPS):
                    assert np.isfinite(float(value)+float(norm))
                    print(seed, step+1, float(value), float(norm), round(time.monotonic()-started, 2), flush=True)
            values = np.asarray(jax.device_get(trace))
            assert np.isfinite(values).all() and values[:, 1].max() > 0
            blob = serialization.to_bytes(w)
            np.savez(stem.with_suffix(".npz"), trace=values, params=count,
                     sha=hashlib.sha256(blob).hexdigest())
            stem.with_suffix(".msgpack").write_bytes(blob)
        rows.append(dict(model="na_dec", seed=seed, **weight("na_dec", seed)[1]))
    publish("orth_controls_training.csv", rows)


def predict(net):
    out = BASE / "pred"
    out.mkdir(exist_ok=True, parents=True)
    kernel = reconstruct_kernel()
    template = dense.init(net, 0)
    prior_init, prior_net = tr.network("query")
    old_template = prior_init(jax.random.key(0), j.zeros((1, 120, 6)))
    params = {}
    for name in ("old", "na", "na_dec"):
        for seed in SEEDS:
            blob, info = weight(name, seed)
            w = serialization.from_bytes(old_template if name == "old" else template, blob)
            params[name, seed] = w, info
    h, plan = read_inputs()
    held, nominal, stamps = m.drive(h[:, -9:], np.tile(plan, (2, 1, 1)))
    same = np.logical_and.accumulate(held == held[:, :1], axis=2)
    prefix = np.concatenate([np.ones_like(same[:, :, :1]), same[:, :, :-1]], axis=2)
    p = held.astype("f")
    n = len(plan)
    ix = np.arange(0, len(h), 32)
    changed = held[ix, ::-1].copy()
    changed[:, :, -1] -= .2
    held2, nom2, st2 = m.drive(h[ix, -9:], changed)
    assert np.array_equal(held2, held[ix, ::-1]) and np.array_equal(nom2, nominal[ix, ::-1])
    assert np.array_equal(st2, stamps[ix, ::-1])
    rows = []

    def record(name, seed, q, permuted, isolated, estimate=None):
        common = np.max(np.abs(q-q[:, :1])[prefix])
        reverse = np.max(np.abs(q[ix, ::-1]-permuted))
        single = np.max(np.abs(q[ix, -1:]-isolated))
        assert max(common, reverse, single) < 1e-5, (name, seed, common, reverse, single)
        qhat = q.reshape(2, n, 9, 200)
        choice = ck.rms(qhat.astype(float)-plan[None, :, :1].astype(float)).argmin(-1)
        assert choice.shape == (2, n) and choice.min() >= 0 and choice.max() < 9
        values = dict(qhat=qhat, choice=choice)
        if estimate is not None:
            values["estimate"] = estimate.reshape(2, n, 8)
        assert all(np.isfinite(a).all() for a in values.values())
        file = out / f"{name}_{seed}.npz"
        if file.exists():
            with np.load(file, allow_pickle=False) as old:
                for key, value in values.items():
                    np.testing.assert_array_equal(value, old[key])
        else:
            np.savez(file, **values)
        rows.append(dict(model=name, seed=seed, histories=len(h), plans=9,
                         weights_sha256=params[name, seed][1]["weights_sha256"] if seed else "",
                         qhat_sha_f32=frozen.digest(qhat),
                         choice_sha_i64=hashlib.sha256(choice.astype("<i8").tobytes()).hexdigest(),
                         estimate_sha_f32=frozen.digest(values["estimate"]) if estimate is not None else "",
                         common_rad=float(common), permuted_rad=float(reverse), isolated_rad=float(single)))
        print(name, seed, common, reverse, single, flush=True)

    # The analytic comparisons share the exact same prepared initial step and decoder.
    fixed = jax.jit(jax.vmap(dyn.analytic))
    solutions, = frozen.batches(lambda a: (fixed(a),), h)
    physics = jax.jit(jax.vmap(dyn.forecast))
    for i, name in ((2, "wide2"), (3, "wide6")):
        z = solutions[:, i]
        q, est, _ = frozen.batches(physics, z, h, p)
        flip = physics(z[ix], h[ix], held2.astype("f"))[0]
        single = physics(z[ix], h[ix], held2[:, :1].astype("f"))[0]
        record(name, 0, q, np.asarray(flip), np.asarray(single), est)
    prep = tr.prepare(h)
    old = jax.jit(prior_net)
    for seed in SEEDS:
        w = params["old", seed][0]

        def run_old(a, b, *rest):
            return old(w, a, rest, b, j.asarray(tr.code("full")))[:2]
        q, est = frozen.batches(run_old, h, p, *prep)
        flip = run_old(h[ix], held2.astype("f"), *(a[ix] for a in prep))[0]
        isolated = run_old(h[ix], held2[:, :1].astype("f"), *(a[ix] for a in prep))[0]
        record("old", seed, q, np.asarray(flip), np.asarray(isolated), est)

    forward = jax.jit(lambda w, a, b, c: dense.rollout(net, w, a, b, c))
    for name in ("kernel", "na", "na_dec"):
        for seed in ((0,) if name == "kernel" else SEEDS):
            def run(a, b, c, d):
                if name == "kernel":
                    return kernel(a, b, d)
                return np.asarray(forward(params[name, seed][0], a, b, c))
            q = np.concatenate([run(h[i:i+32], nominal[i:i+32], stamps[i:i+32], held[i:i+32])
                                for i in range(0, len(h), 32)])
            flip = run(h[ix], nom2, st2, held2)
            isolated = run(h[ix], nom2[:, :1], st2[:, :1], held2[:, :1])
            record(name, seed, q, flip, isolated)
    assert len(rows) == 12
    publish("orth_controls.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()
    assert jax.default_backend() == "gpu" and jax.config.jax_default_matmul_precision == "highest"
    net = m.official()
    for model in ("na", "old"):
        for seed in SEEDS:
            weight(model, seed)
    print("Pinned implementation and six existing checkpoints verified", flush=True)
    if args.train:
        train(net)
    if args.predict:
        predict(net)


if __name__ == "__main__":
    main()
