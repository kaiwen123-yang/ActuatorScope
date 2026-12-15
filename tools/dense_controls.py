"""AS-009JN: 120-frame position-supervised controls. Fit train only, export unscored plans."""
import argparse
import hashlib
import time

from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax
from scipy.io import loadmat
from scipy.linalg import solve, toeplitz

import causal_kernel as ck
import matched_axis as m
from freeze_matched import HOLD, save

DEST = ck.LOCAL / "joint"
SCALES = np.asarray([.4, .18, 8., .006, 1., 4.], dtype="f")
WIDTH = 15 * len(SCALES)


def histories(source):
    data = loadmat(source, variable_names=["past", "stress"])
    h = np.concatenate([data[k][-120:, :6].transpose(2, 0, 1) for k in ("past", "stress")])
    assert h.shape[1:] == (120, 6) and np.isfinite(h).all()
    return h.astype("f")


def init(net, seed):
    return net.init(jax.random.key(seed), j.zeros((1, 8*WIDTH)), j.zeros((1, WIDTH)), training=False)


def rollout(net, w, history, nominal, stamps, rng=None):
    """Shift one token at each 17 ms update. Only the next sampled instant is simulated."""
    n, k = stamps.shape[:2]
    scaled = history / j.asarray(SCALES)
    past = j.broadcast_to(scaled.reshape(n, 1, 8, WIDTH), (n, k, 8, WIDTH))
    zero = j.zeros((n, k))
    training = rng is not None
    keys = jax.random.split(rng, len(m.START)) if training else j.arange(len(m.START))

    def block(carry, inputs):
        dx, dv, prior = carry
        frame, key = inputs
        r, qd, vd, amp = j.moveaxis(frame, -1, 0)
        now = j.stack((r, qd+dx, vd+dv, zero, zero, amp), -1) / j.asarray(SCALES)
        token = j.pad(now, ((0, 0), (0, 0), (WIDTH-6, 0)))

        def apply(z, t):
            return net.apply(w, z.reshape(n, -1), t, ts=.017, training=training,
                             rngs={"dropout": key} if training else None)[0][:, 0]
        raw = jax.vmap(apply, in_axes=(1, 1), out_axes=1)(prior, token)
        control = .65 * j.tanh(raw)
        path = j.einsum("tij,bkj->bkti", j.asarray(m.MAP), j.stack((dx, dv, control), -1))
        tokens = j.concatenate([prior[:, :, 1:], token[:, :, None]], axis=2)
        return (path[:, :, -1, 0], path[:, :, -1, 1], tokens), path[..., 0]

    _, blocks = jax.lax.scan(block, (zero, zero, past), (j.moveaxis(stamps, 2, 0), keys))
    offsets = blocks.transpose(1, 2, 0, 3).reshape(n, k, -1)[..., :199]
    return nominal + j.concatenate([zero[..., None], offsets], -1)


def train(net):
    h = histories(ck.RAW / "train/signals.mat")
    plans, target = (a.astype("f") for a in m.training_pair(True))
    assert h.shape == (1536, 120, 6) and plans.shape == target.shape == (768, 5, 200)
    _, base, stamps = m.drive(h[:, -9:], np.tile(plans, (2, 1, 1)))
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5, 1e-4, 20, m.STEPS, 5e-6), weight_decay=.0001))

    def loss(w, h, d, s, y, key):
        err = 100*(rollout(net, w, h, d, s, key) - y)
        return j.mean(j.sqrt(1.+err**2)-1.)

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


def fit_dense_kernel():
    """Same fits as freeze_matched.fit_sampled_kernel, keeping all 120 history samples."""
    h = histories(ck.RAW / "train/signals.mat").astype(float)
    p, y = m.training_pair(True)
    assert np.array_equal(p, p[:, :, HOLD])
    taps = []
    for start, b in ((0, 1), (100, 3)):
        pulse = .5 * (p[:, b, start:] - p[:, b+1, start:])
        u = pulse.mean(0)
        assert np.max(np.abs(pulse-u)) < 1e-7
        x = toeplitz(np.r_[0., u[:-1]], np.zeros(len(u)-1))
        d = .5 * (y[:, b, start:] - y[:, b+1, start:])
        taps.append(solve(x.T@x + 1e-5*np.eye(len(u)-1), x.T@d.T, assume_a="pos").T)
    taps = np.column_stack(taps)
    intercept = (y-ck.convolve(p-p[:, :, :1], taps)).mean(axis=1)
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
        target = path[:, None] + ck.convolve(held-held[:, :, :1], w[:, 199:])
        output = nominal.copy()
        state = np.zeros((*held.shape[:2], 2), "f")
        for t in m.START:
            stop = min(t+m.PERIOD, 200)
            basis = m.MAP[:stop-t]
            free = state@basis[:, 0, :2].T
            influence = basis[:, 0, 2]
            desired = target[..., t:stop] - nominal[..., t:stop] - free
            u = np.clip((desired@influence)/(influence@influence), -.65, .65).astype("f")
            output[..., t:stop] += free + u[..., None]*influence
            state = state@basis[-1, :, :2].T + u[..., None]*basis[-1, :, 2]
        return output
    return kernel, ck.digest(design), ck.digest(targets)


def predict(net):
    # Freeze all learnable components before loading the new inputs.
    template = init(net, 0)
    weights = {}
    logs = {}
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
    t0 = time.monotonic()
    kernel, x_sha, y_sha = fit_dense_kernel()
    logs[0] = dict(model="kernel", seed=0, params="", steps="", batch="",
                   seconds=time.monotonic()-t0, initial_loss="", last_loss="", last50_mean="",
                   max_preclip_norm="", sha256="")
    path = ck.LOCAL / "factorial/inputs.mat"
    h = histories(path)
    inputs = loadmat(path, variable_names=["past", "stress", "plan"])
    plan = inputs["plan"].transpose(1, 2, 0)
    assert h.shape == (4608, 120, 6) and plan.shape == (2304, 9, 200)
    manifest = ck.read_rows("factorial_manifest.csv")
    assert len(manifest) == len(plan)
    for i, row in enumerate(manifest):
        assert int(row["local_column"]) == i+1
        for key in ("past", "stress", "plan"):
            a = inputs[key][:, i, :] if key == "plan" else inputs[key][:, :, i]
            assert ck.digest(a) == row[key+"_sha256"]
    held, nominal, stamps = m.drive(h[:, -9:], np.tile(plan, (2, 1, 1)))
    assert np.all(held[:, :, 0] == held[:, :1, 0])
    same = np.logical_and.accumulate(held == held[:, :1], axis=2)
    prefix = np.concatenate([np.ones_like(same[:, :, :1]), same[:, :, :-1]], axis=2)
    checks = np.arange(0, len(h), 48)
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
        save(DEST, name, pred, plan)
        result = DEST / (name+".npz")
        with np.load(result) as z:
            assert z["qhat"].shape == (2, 2304, 9, 200)
            assert z["choice"].shape == (2, 2304)
            cost = np.mean((z["qhat"].astype(float)-plan[None, :, :1].astype(float))**2, axis=-1)
            assert np.array_equal(z["choice"], np.argmin(np.sqrt(cost), axis=-1))
        output.append(dict(**logs[seed], train_parents=192, frames=120,
                           design_sha256="" if seed else x_sha, target_sha256="" if seed else y_sha,
                           qhat_sha256=ck.digest(pred.reshape(2, 2304, 9, 200)),
                           common_rad=float(diffs[0]), permuted_rad=float(diffs[1]),
                           isolated_rad=float(diffs[2])))
        print(name, diffs, flush=True)
    # Keep the first run's elapsed seconds on an otherwise identical replay.
    if (ck.OUT / "dense_controls.csv").is_file():
        prior = ck.read_rows("dense_controls.csv")
        if len(prior) == len(output) and all(
            all(k == "seconds" or old.get(k) == str(v) for k, v in new.items())
            for old, new in zip(prior, output)
        ):
            print("Identical forecasts and training summary, preserved original timings.")
            return
        raise ValueError("Dense-control replay changed. Compare local artifacts before replacing results.")
    ck.write_rows("dense_controls.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Fit and store three networks")
    parser.add_argument("--predict", action="store_true", help="Export forecasts without labels")
    args = parser.parse_args()
    if jax.config.jax_default_matmul_precision != "highest":
        raise ValueError("Use JAX_DEFAULT_MATMUL_PRECISION=highest")
    DEST.mkdir(exist_ok=True, parents=True)
    net = m.official()
    print(jax.devices(), net, flush=True)
    if args.train:
        train(net)
    if args.predict:
        predict(net)


if __name__ == "__main__":
    main()
