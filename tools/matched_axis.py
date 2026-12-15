"""AS-008NC: full official network on the common one-axis protocol.
The external implementation stays in NA_ROOT. No new-condition labels are inputs.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np
import optax
import yaml
from flax import serialization

import causal_kernel as ck
from axis_train import features

OUT = ck.LOCAL / "matched"
MODELS = ("direct", "residual", "paired")
SEEDS = (5101, 5102, 5103)
BATCH, STEPS = 16, 400
PERIOD = 17
START = np.arange(1, 200, PERIOD)  # one pending step, then the new requests take effect
MASS = .0055
MODULE = "524a53b9d73ca27c7808ae052c472fbe9295bfdebb725c1e153e616216029490"
CONFIG = "661dcce5c756e32e6eca565d11f26ac1c4b3333655b793183659bd7784cfad69"


def official():
    base = Path(os.environ["NA_ROOT"])
    src, cfg = base / "models/transformer.py", base / "configs/weight_all.yaml"
    for file, sha in ((src, MODULE), (cfg, CONFIG)):
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Expected the pinned release for {file.name}")
    spec = importlib.util.spec_from_file_location("external_transformer", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = yaml.safe_load(cfg.read_text())
    fields = ("hidden_dim", "latent_dim", "num_heads", "num_layers", "d_ff",
              "pool_type", "use_gated_attention", "dropout_rate")
    assert meta["history_length"] == 8 and meta["data_dt"] == .017
    return mod.TransformerActuator(n_joints=1, **{k: meta[k] for k in fields})


def mechanical_map():
    """Linearized error dynamics about the shared drive, held extra torque per block."""
    basis = np.eye(3)
    maps = []
    for _ in range(PERIOD):
        x, v, force = basis
        vn = v + .001*(force-25*x-.60*v)/MASS
        basis = np.stack([x+.0005*(v+vn), vn, force])
        maps.append(basis[:2].copy())
    return np.asarray(maps, np.float32)


MAP = mechanical_map()


def drive(h, plans):
    """Identical sampled inputs and independently propagated nominal drive for every head."""
    n, k, length = plans.shape
    assert h.shape == (n, 9, 6) and length == 200
    # plans are issued at ticks 0,17,...,187 and held. Applied one tick later.
    held = plans[:, :, (np.arange(length)//PERIOD)*PERIOD].astype(float)
    u, angle, vel, age, _, current = np.moveaxis(h[:, -1].astype(float), -1, 0)
    def tile(x):
        return np.broadcast_to(x[:, None], (n, k)).copy()
    q = tile(angle + vel*(age+.001))
    v, i = tile(vel), tile(current)
    z = np.zeros_like(q)
    y, samples = [], []
    for t in range(200):
        ref = tile(u) if t == 0 else held[:, :, t-1]
        if (t-1) % PERIOD == 0:
            samples.append(np.stack((ref, q, v, i), -1))
        e = ref-q
        raw = 25*e - .6*v + z
        limited = np.clip(raw, -3., 3.)
        z = z + .001*(70*e + 15*(limited-raw))
        i1 = .5*i + .5*limited/.6
        v1 = v + .001*.3*(i+i1)/MASS
        q = q + .0005*(v+v1)
        y.append(q)
        v, i = v1, i1
    # Only states and currents at block starts go to the model.
    stamps = np.stack(samples, 2)
    assert stamps.shape == (n, k, len(START), 4)
    return held, np.stack(y, -1).astype("f"), stamps.astype("f")


def rollout(net, weights, h, nominal, stamps, mode, rng=None):
    # Identical dynamics. At a block start the direct head replaces the current
    # torque estimate, while the residual head corrects it. Within-block drive
    # changes are carried by the same nominal trajectory in both cases.
    n, k = stamps.shape[:2]
    past = j.broadcast_to(h[:, None, 1:], (n, k, 8, 6))
    zero = j.zeros((n, k))
    train = rng is not None
    keys = jax.random.split(rng, len(START)) if train else j.arange(len(START))

    def block(carry, inputs):
        x, v, history = carry
        frame, key = inputs
        r, qd, vd, amp = j.moveaxis(frame, -1, 0)
        current = j.stack([r, qd+x, vd+v, zero, zero, amp], -1)
        group = j.concatenate((history, current[..., None, :]), axis=2)
        f = features(group)
        def apply(z):
            return net.apply(weights, z[:, :8].reshape(n, -1), z[:, -1],
                             ts=.017, training=train,
                             rngs={"dropout": key} if train else None)[0][:, 0]
        # Share the dropout realization across branches of a training example.
        raw = jax.vmap(apply, in_axes=1, out_axes=1)(f)
        correction = j.where(mode == 0, 3*j.tanh(raw) - .6*amp, .65*j.tanh(raw))
        vals = j.stack((x, v, correction), -1)
        path = j.einsum("tij,bkj->bkti", j.asarray(MAP), vals)
        return (path[:, :, -1, 0], path[:, :, -1, 1], group[:, :, 1:]), path[..., 0]

    _, all_x = jax.lax.scan(block, (zero, zero, past), (j.moveaxis(stamps, 2, 0), keys))
    offsets = all_x.transpose(1, 2, 0, 3).reshape(n, k, -1)[..., :199]
    return nominal + j.concatenate([zero[..., None], offsets], -1)


def init(net, seed):
    return net.init(jax.random.key(seed), j.zeros((1, 56)), j.zeros((1, 7)), training=False)


def training_pair(held_labels):
    p = ck.branches("train", "plan")
    if not held_labels:
        return p, ck.branches("train", "q")
    from scipy.io import loadmat
    z = loadmat(ck.LOCAL / "new_conditions/train_held.mat", variable_names=["plan", "q"])
    rows = ck.read_rows("held_training.csv")
    assert len(rows) == 5
    for key in ("plan", "q"):
        assert z[key].shape == (200, 768, 5)
        for k, row in enumerate(rows):
            assert ck.digest(z[key][:, :, k]) == row[key+"_sha256"]
    hp = z["plan"].transpose(1, 2, 0)
    assert np.array_equal(hp, p[:, :, (np.arange(200)//PERIOD)*PERIOD])
    return hp.astype(float), z["q"].transpose(1, 2, 0).astype(float)


def train(args):
    output = ck.LOCAL / "matched17" if args.held_labels else OUT
    output.mkdir(exist_ok=True, parents=True)
    net = official()
    h = np.concatenate(ck.histories("train", PERIOD)).astype("f")
    plans, target = (a.astype("f") for a in training_pair(args.held_labels))
    _, nominal, stamps = drive(h, np.tile(plans, (2, 1, 1)))
    assert target.shape == (768, 5, 200)
    print(jax.devices(), jax.config.jax_default_matmul_precision, net, flush=True)
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5, 1e-4, 20, STEPS, 5e-6), weight_decay=.0001))

    def loss(w, h, d, s, y, mode, key):
        err = 100*(rollout(net, w, h, d, s, mode, key)-y)
        def cost(e):
            return j.mean(j.sqrt(1.+e**2)-1.)
        return cost(err) + j.where(mode == 2, 2., 0.)*cost(err[:, 1:]-err[:, :1])

    @jax.jit
    def update(w, opt, batch, mode, key):
        value, grad = jax.value_and_grad(loss)(w, *batch, mode, key)
        delta, opt = tx.update(grad, opt, w)
        return optax.apply_updates(w, delta), opt, value, optax.global_norm(grad)

    for seed in args.seed:
        for name in args.model:
            dest = output / f"{name}_{seed}"
            if dest.with_suffix(".npz").exists() and not args.replace:
                raise FileExistsError(f"{dest.name} already trained, pass --replace to refit")
            w = init(net, seed)
            count = sum(a.size for a in jax.tree.leaves(w))
            print("Start", dest.name, count, flush=True)
            opt, rng = tx.init(w), np.random.default_rng(seed)
            mode = j.asarray(MODELS.index(name))
            t0 = time.monotonic()
            trace = []
            for step in range(STEPS):
                ix = rng.integers(len(h), size=BATCH)
                batch = h[ix], nominal[ix], stamps[ix], target[ix % len(target)]
                w, opt, value, norm = update(w, opt, batch, mode, jax.random.fold_in(jax.random.key(seed+100), step))
                trace.append((value, norm))
                if step+1 in (1, 20, 100, 200, 300, STEPS):
                    a, b = float(value), float(norm)
                    assert np.isfinite(a+b)
                    print(dest.name, step+1, round(a, 5), round(b, 5), round(time.monotonic()-t0, 2), flush=True)
            log = np.asarray(jax.device_get(trace))
            assert np.isfinite(log).all() and log[:, 1].max() > 0
            data = serialization.to_bytes(w)
            dest.with_suffix(".msgpack").write_bytes(data)
            np.savez(dest.with_suffix(".npz"), trace=log, params=count,
                     sha=hashlib.sha256(data).hexdigest(), seconds=time.monotonic()-t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--model", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--held-labels", action="store_true", help="AS-010T training and separate cache")
    train(parser.parse_args())
