"""AS-009A. Independent single-axis development experiment. No upstream implementation.
Run from the project root after building AS-009B. Predictions and weights stay local.
"""
import argparse
import hashlib
import time
from pathlib import Path

import flax.linen as nn
from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "local" / "axis"
STEPS = 600
BATCH = 64
MODES = ("hold", "drive", "residual", "state", "paired")
SEEDS = (5101, 5102, 5103)


def get_data(split, stride):
    """History by receive clock. No validation label or drive-response field requested."""
    folder = ROOT / "data/raw/continuous_v3" / split
    s = loadmat(folder / "signals.mat", variable_names=["past", "stress"])
    data = loadmat(ROOT / "local/branches" / f"{split}.mat",
                   variable_names=["plan", "q"] if split == "train" else ["plan"])
    p = data["plan"].transpose(1, 2, 0)
    idx = 199 - np.arange(8, -1, -1) * stride
    h = np.concatenate([s[k][idx, :6].transpose(2, 0, 1) for k in ("past", "stress")])
    assert idx.min() >= 0 and p.shape == ((768, 5, 200) if split == "train" else (384, 9, 200))
    assert h.shape == (2 * len(p), 9, 6) and np.isfinite(h).all() and np.isfinite(p).all()
    if split == "train":
        return h, p, data["q"].transpose(1, 2, 0)
    return h, p


class Encoder(nn.Module):
    """Nine tokens, query-gated four-head attention, trajectory-supervised torque."""
    @nn.compact
    def __call__(self, z):
        width = 32
        pos = self.param("pos", nn.initializers.normal(.02), (9, width))
        x = nn.Dense(width)(z) + pos
        for _ in range(2):
            pre = nn.LayerNorm()(x)
            q, k, v, g = j.split(nn.Dense(4 * width)(pre), 4, axis=-1)
            q, k, v = [a.reshape((-1, 9, 4, 8)) for a in (q, k, v)]
            weights = nn.softmax(j.einsum("bthd,bshd->bhts", q, k) / j.sqrt(8.), axis=-1)
            mix = j.einsum("bhts,bshd->bthd", weights, v).reshape(x.shape)
            x = x + nn.Dense(width)(mix * nn.sigmoid(g))
            x = x + nn.Dense(width)(nn.gelu(nn.Dense(64)(nn.LayerNorm()(x))))
        emb = nn.LayerNorm()(x).mean(axis=1)
        y = nn.silu(nn.Dense(width)(nn.silu(nn.Dense(16)(emb))))
        return nn.Dense(1)(y)[:, 0], nn.Dense(6)(emb)


def features(h):
    u, q, w, age, repeat, i = j.moveaxis(h, -1, 0)
    return j.stack([u / .4, q / .18, w / 8, age / .006, repeat, i / 4, (u-q) / .4], -1)


def rollout(params, h, plan, mode):
    """One shared history estimate, 1 ms dynamics, slower neural correction.
    0 = held telemetry, 1 = synthetic drive, 2 = drive + residual,
    3 = residual and adaptive initial drive state / dynamics.
    """
    def encode(history):
        return Encoder().apply(params, features(history))

    B, K, _ = plan.shape
    def copies(a):
        return j.repeat(a, K, axis=0)

    # Backward speed and rotor angle are received, load position and speed are unknown.
    _, x = encode(h)
    dq, dv, bias, inertia, time_scale, di = j.tanh(x).T
    u, q, v, age, _, i = h[:, -1].T
    q = q + v * (.001 + age) + .05 * dq
    v = v + 5. * dv
    adapt = (mode >= 3).astype(j.float32)
    mass = copies(.0055 * (1. + .35 * inertia * adapt))
    alpha = copies(.5 + .35 * time_scale * adapt)
    base = (copies(q), copies(v), copies(i + adapt * 2. * di), copies(adapt * bias),
            copies(h[:, 1:]))
    u = j.concatenate([copies(u)[:, None], plan.reshape(B*K, 200)[:, :-1]], axis=1)
    # First block advances 1 ms on the delayed old target. Mask padded substeps.
    grid = j.arange(21)[:, None] * 10 - 9 + j.arange(10)[None, :]
    valid = (grid >= 0) & (grid < 200)
    blocks = u[:, j.clip(grid, 0, 199)].transpose(1, 2, 0)

    def block(state, inputs):
        q, v, i, z, history = state
        refs, active = inputs
        token = j.stack([refs[0], q, v, j.zeros_like(q), j.zeros_like(q), i], -1)
        seq = j.concatenate([history, token[:, None]], axis=1)
        raw, _ = encode(seq)

        def substep(carry, step):
            q, v, i, z = carry
            r, ok = step
            e = r - q
            demand = 25.*e - .60*v + z
            clipped = j.clip(demand, -3., 3.)
            new_i = i + alpha * (clipped / .6 - i)
            new_z = z + .001 * (70.*e + 15.*(clipped-demand))
            # The effective torque is a propagation variable, never a torque label.
            direct = 3. * j.tanh(raw)
            corrected = .3 * (i + new_i) + .5 * j.tanh(raw)
            tau = j.where(mode < 2, direct, corrected)
            v1 = v + .001 * tau / mass
            q1 = q + .0005 * (v + v1)
            out = (q1, v1, j.where(mode == 0, i, new_i), new_z)
            new = tuple(j.where(ok, a, b) for a, b in zip(out, carry))
            return new, new[0]

        updated, series = jax.lax.scan(substep, (q, v, i, z), (refs, active))
        return (*updated, seq[:, 1:]), series

    _, pred = jax.lax.scan(block, base, (blocks, valid))
    return pred.reshape(210, B, K)[9:209].transpose(1, 2, 0)


def loss(params, h, p, y, mode):
    errors = (rollout(params, h, p, mode) - y) * 100.
    def robust(e):
        return j.mean(j.sqrt(1. + e*e) - 1.)
    return robust(errors) + j.where(mode == 4, 2., 0.) * robust(errors[:, 1:] - errors[:, :1])


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def fit(args):
    CACHE.mkdir(parents=True, exist_ok=True)
    tx = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(
        optax.cosine_decay_schedule(.001, STEPS, alpha=.05), weight_decay=.0001))

    @jax.jit
    def update(params, state, h, p, y, mode):
        value, grad = jax.value_and_grad(loss)(params, h, p, y, mode)
        delta, state = tx.update(grad, state, params)
        return optax.apply_updates(params, delta), state, value, optax.global_norm(grad)

    predict = jax.jit(rollout)
    for stride in args.stride:
        th, tp, ty = get_data("train", stride)
        vh, vp = get_data("val", stride)
        for name in args.mode:
            mode = j.asarray(MODES.index(name))
            for seed in args.seed:
                stem = f"{name}_{stride}_{seed}"
                print("Running", stem, flush=True)
                rng = np.random.default_rng(seed)
                params = Encoder().init(jax.random.key(seed), j.zeros((1, 9, 7)))
                state = tx.init(params)
                count = sum(p.size for p in jax.tree.leaves(params))
                tic = time.monotonic()
                train_log = []
                for _ in range(STEPS if not args.smoke else 3):
                    idx = rng.integers(len(th), size=BATCH)
                    jdx = idx % len(tp)
                    params, state, val, norm = update(params, state, th[idx], tp[jdx], ty[jdx], mode)
                    train_log.append((val, norm))
                log = np.asarray(jax.device_get(train_log))
                assert np.isfinite(log).all() and np.max(log[:, 1]) > 0
                print(f"{time.monotonic()-tic:.2f} s incl. any compilation", log[0], log[-1])
                if args.smoke:
                    continue
                forecasts = []
                for start in range(0, len(vh), BATCH):
                    idx = np.arange(start, start+BATCH)
                    forecasts.append(np.asarray(predict(params, vh[idx], vp[idx % len(vp)], mode)))
                f = np.concatenate(forecasts).reshape(2, 384, 9, 200)
                assert np.isfinite(f).all()
                costs = np.sqrt(np.mean((f[:, :, :5].astype(float)-vp[None, :, :1])**2, axis=-1))
                choice = costs.argmin(-1)
                for k, cut in enumerate((2, 2, 102, 102, 41, 101, 161, 200), 1):
                    assert np.max(np.abs(f[:, :, k, :cut] - f[:, :, 0, :cut])) < 1e-6
                (CACHE / f"{stem}.msgpack").write_bytes(serialization.to_bytes(params))
                np.savez(CACHE / f"{stem}.npz", qhat=f, choice=choice, log=log, params=count)
                print("Frozen", stem, digest(f), "parameters", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, nargs="+", default=[10, 17], choices=[10, 17])
    parser.add_argument("--seed", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--mode", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--smoke", action="store_true")
    fit(parser.parse_args())
