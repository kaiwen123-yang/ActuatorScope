"""AS-009A checkpoint audit. Run with JAX_PLATFORMS=cpu and -B.

Without arguments check the entire 5 x 2 x 3 panel. Positional run names
select a subset, e.g. python -B tools/replay_axis.py hold_10_5101.
Only validation history and proposed commands are needed. No labels.
No files change unless --write is supplied. CPU isolation and the independent
reconstruction must agree with the CPU batch to 1e-5 rad. Cross-device drift
is always reported and fails the command with --strict-device.
"""
import argparse
import csv
import hashlib
import itertools
import time
import zipfile
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import loadmat
from scipy.special import expit, softmax

import axis_train

ROOT = Path(__file__).resolve().parents[1]
MODES = ("hold", "drive", "residual", "state", "paired")
RUNS = {f"{m}_{s}_{i}": (m, s) for m, s, i in
        itertools.product(MODES, (10, 17), (5101, 5102, 5103))}
# Both members, both entry types, both observation profiles. Zero-based.
COLS = [0, 129, 258, 383]
# Original 0.01 mrad check, also reported separately for cross-device drift.
ATOL = 1e-5


def inputs():
    def rows(file):
        with (ROOT / "results" / file).open(encoding="utf-8-sig", newline="") as stream:
            return [r for r in csv.DictReader(stream) if r["split"] == "val"]

    def sha(a):
        return hashlib.sha256(a.astype("<f4").tobytes(order="F")).hexdigest()

    history = loadmat(ROOT / "data/raw/continuous_v3/val/signals.mat",
                      variable_names=["past", "stress", "plan"])
    plan = loadmat(ROOT / "local/branches/val.mat", variable_names=["plan"])["plan"]
    assert plan.shape == (200, 384, 9)
    np.testing.assert_array_equal(plan[:, :, 0], history["plan"])
    manifest = rows("continuous_manifest.csv")
    assert len(manifest) == 384
    for c, row in enumerate(manifest):
        assert int(row["local_column"]) == c + 1
        for channel in ("past", "stress"):
            assert sha(history[channel][:, :, c]) == row[channel + "_sha256"]
    branches = rows("branch_manifest.csv")
    assert len(branches) == 9
    for k, row in enumerate(branches):
        assert int(row["index"]) == k + 1 and sha(plan[:, :, k]) == row["plan_sha256"]
    sampled = {}
    for stride in (10, 17):
        parts = []
        for column in ("past", "stress"):
            h = history[column][199 - stride*8::stride, :6, :]
            same = h[:, :, ::2] == h[:, :, 1::2]
            print(f"stride {stride}, {column}, identical A/B of 192 pairs: "
                  f"sent {same[:, 0].all(0).sum()}, all six {same.all((0, 1)).sum()}")
            parts.append(h.transpose(2, 0, 1))
        sampled[stride] = np.concatenate(parts)
        values = axis_train.get_data("val", stride)
        np.testing.assert_array_equal(values[0], sampled[stride])
        np.testing.assert_array_equal(values[1], plan.transpose(1, 2, 0))
    return sampled, plan.transpose(1, 2, 0)


def encoder(p, history):
    """Independent NumPy reconstruction of the two Flax attention blocks."""
    def dense(k, x):
        w = p[f"Dense_{k}"]
        return x @ w["kernel"] + w["bias"]

    def norm(k, x):
        w = p[f"LayerNorm_{k}"]
        return ((x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
                * w["scale"] + w["bias"])

    def silu(x):
        return x * expit(x)

    z = np.concatenate([history, history[..., :1] - history[..., 1:2]], -1)
    x = dense(0, z / [.4, .18, 8, .006, 1, 4, .4]) + p["pos"]
    for layer in range(2):
        k = 1 + 4 * layer
        a = dense(k, norm(2 * layer, x))
        q, key, v, gate = np.split(a, 4, axis=2)
        q, key, v = [b.reshape(-1, 9, 4, 8).transpose(0, 2, 1, 3) for b in (q, key, v)]
        attn = softmax(q @ key.swapaxes(-2, -1) / np.sqrt(8), axis=-1)
        mix = (attn @ v).transpose(0, 2, 1, 3).reshape(x.shape)
        x = x + dense(k+1, mix * expit(gate))
        y = dense(k+3, norm(2 * layer + 1, x))
        gelu = .5 * y * (1 + np.tanh(np.sqrt(2 / np.pi) * (y + .044715 * y**3)))
        x = x + dense(k+2, gelu)
    emb = norm(4, x).mean(1)
    torque = dense(11, silu(dense(9, silu(dense(10, emb)))))
    return np.tanh(torque[:, 0]), np.tanh(dense(12, emb)).T


def reference(p, h, plans, name):
    """Float64, one step per tick, with no scan padding or candidate axis."""
    h = np.repeat(h.astype(float), plans.shape[1], axis=0)
    future = plans.reshape(len(h), 200).astype(float)
    dq, dv, bias, inertia, time_scale, di = encoder(p, h)[1]
    last, q, v, age, _, current = h[:, -1, :].T
    q = q + v * (.001 + age) + .05 * dq
    v = v + 5 * dv
    adapt = name in ("state", "paired")
    mass = .0055 * (1 + .35 * inertia * adapt)
    alpha = .5 + .35 * time_scale * adapt
    current = current + 2 * di * adapt
    integral = bias * adapt
    pred = np.empty_like(future)
    for tick in range(200):
        target = last if tick == 0 else future[:, tick - 1]
        if tick == 0 or tick % 10 == 1:
            token = np.stack([target, q, v, q*0, q*0, current], axis=1)
            h = np.concatenate([h[:, 1:], token[:, None]], axis=1)
            drive, _ = encoder(p, h)
        request = 25 * (target - q) - .60 * v + integral
        limited = request.clip(-3, 3)
        integral += .001 * (70 * (target - q) + 15 * (limited - request))
        updated = current + alpha * (limited / .6 - current)
        if name in ("hold", "drive"):
            torque = 3 * drive
        else:
            torque = .3 * (current + updated) + .5 * drive
        if name != "hold":
            current = updated
        step = .001 * torque / mass
        q += .001 * (v + .5 * step)
        v += step
        pred[:, tick] = q
    return pred.reshape(plans.shape)


def replay(stem, histories, plan, predict):
    model, stride = RUNS[stem]
    path = ROOT / "local/axis" / stem
    weights = serialization.msgpack_restore(path.with_suffix(".msgpack").read_bytes())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
        cached, choices, log = saved["qhat"], saved["choice"], saved["log"]
        assert int(saved["params"]) == sum(x.size for x in jax.tree.leaves(weights)) == 21111
    assert cached.shape == (2, 384, 9, 200) and np.isfinite(cached).all()
    assert log.shape == (600, 2) and np.isfinite(log).all() and np.max(log[:, 1]) > 0
    costs = ((cached[:, :, :5].astype(float) - plan[None, :, :1])**2).mean(-1)
    np.testing.assert_array_equal(costs.argmin(-1), choices)
    for k, shared in enumerate([1, 1, 101, 101, 40, 100, 160, 199], 1):
        np.testing.assert_array_equal(plan[:, 0, :shared], plan[:, k, :shared])
        np.testing.assert_allclose(cached[:, :, k, :shared+1], cached[:, :, 0, :shared+1],
                                   atol=1e-6, rtol=0)

    all_h = histories[stride]
    mode = jnp.asarray(MODES.index(model))
    full = np.concatenate([
        np.asarray(predict(weights, all_h[k:k+64], plan[k % 384:k % 384 + 64], mode))
        for k in range(0, len(all_h), 64)
    ]).reshape(cached.shape)
    # Pairing check independent of bitwise precision. A shifted trace sequence
    # should never identify the checkpoint better than the original sequence.
    gap = full.astype(float) - cached
    assert np.isfinite(gap).all() and np.linalg.norm(gap) < np.linalg.norm(
        full - np.roll(cached, 1, axis=1))
    cpu_cost = ((full[:, :, :5].astype(float) - plan[None, :, :1])**2).mean(-1)
    flips = np.count_nonzero(cpu_cost.argmin(-1) != choices)
    np.testing.assert_array_equal(full[:, :, 0], full[:, :, -1])
    h = all_h[COLS + [c + 384 for c in COLS]]
    plans = plan[COLS * 2]
    batch = full[:, COLS].reshape(plans.shape)
    single = np.empty_like(batch)
    for c, k in itertools.product(range(len(h)), range(9)):
        single[c, k] = np.asarray(predict(weights, h[c:c+1], plans[c:c+1, k:k+1], mode))[0, 0]
    independent = reference(weights["params"], h, plans, model)
    for a in (single, independent):
        np.testing.assert_allclose(a, batch, atol=ATOL, rtol=0)
        np.testing.assert_array_equal(a[:, 0], a[:, -1])
    distances = [np.max(np.abs(single - batch)), np.max(np.abs(independent - batch)),
                 np.max(np.abs(gap)), np.sqrt(np.mean(gap**2)), flips]
    print(stem, " ".join(f"{d:.4g}" for d in distances), flush=True)
    return {
        "mode": model, "stride_ms": stride, "seed": int(stem.split("_")[-1]),
        "validation_histories": len(all_h), "branches": plans.shape[1],
        "isolated_replays": len(h) * plans.shape[1], "horizon_ms": plans.shape[2],
        "max_cpu_single_batch_rad": distances[0], "max_numpy_cpu_rad": distances[1],
        "max_cpu_cache_rad": distances[2], "rms_cpu_cache_rad": distances[3],
        "different_choices": flips, "threshold_rad": ATOL,
        "exceeds_threshold": int(distances[2] > ATOL),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="model_stride_seed, default all 30")
    parser.add_argument("--strict-device", action="store_true",
                        help="also require CPU vs saved forecasts within 1e-5 rad")
    parser.add_argument("--write", action="store_true",
                        help="write results/axis_replay.csv for the full panel")
    parser.add_argument("--wait-seconds", type=int, default=0,
                        help="allow time for the panel to finish before failing on a missing file")
    args = parser.parse_args()
    runs = args.runs or list(RUNS)
    if not __debug__ or jax.default_backend() != "cpu":
        parser.error("use JAX_PLATFORMS=cpu, with Python assertions enabled")
    if not set(runs) <= RUNS.keys() or len(runs) != len(set(runs)):
        parser.error("unknown or repeated run name")
    if args.write and args.runs:
        parser.error("--write requires the complete panel in the default order")
    histories, plan = inputs()
    predict = jax.jit(axis_train.rollout)
    print("rad: max CPU single/batch, max NumPy/CPU, max CPU/cache, RMS CPU/cache, choice flips")
    deadline = time.monotonic() + args.wait_seconds
    rows = []
    for stem in runs:
        cache = ROOT / "local/axis" / stem
        while not (cache.with_suffix(".msgpack").is_file()
                   and zipfile.is_zipfile(cache.with_suffix(".npz"))):
            if time.monotonic() >= deadline:
                parser.error(f"checkpoint or predictions missing for {stem}")
            time.sleep(2)
        rows.append(replay(stem, histories, plan, predict))
    if args.write:
        with (ROOT / "results/axis_replay.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    errors = np.array([[row[key] for key in (
        "max_cpu_single_batch_rad", "max_numpy_cpu_rad", "max_cpu_cache_rad",
        "rms_cpu_cache_rad", "different_choices")] for row in rows])
    print(f"CPU checks passed for {len(runs)} checkpoints: {len(runs)*768*9} batch, "
          f"{len(runs)*len(COLS)*2*9} isolated and independent sequences of 200 samples.")
    print("Max CPU single/batch and NumPy/CPU errors (rad):", errors[:, :2].max(axis=0))
    excess = np.count_nonzero(errors[:, 2] > ATOL)
    print(f"CPU/cache max {errors[:,2].max():.8g} rad, overall RMS "
          f"{np.sqrt(np.mean(errors[:,3]**2)):.8g} rad, "
          f"{int(errors[:,4].sum())}/{len(runs)*768} different choices, "
          f"{excess}/{len(runs)} checkpoints exceed {ATOL:g} rad.")
    if args.strict_device and excess:
        raise SystemExit("CPU/cache cross-device tolerance exceeded")


if __name__ == "__main__":
    main()
