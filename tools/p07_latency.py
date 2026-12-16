"""AS-P07L. Synchronous B=1 feedback selection on one stream. No response labels."""
import argparse
import csv
from hashlib import sha256
from time import perf_counter_ns

from flax import serialization
import jax
import jax.numpy as j
import numpy as np

import mm_physics as dyn
import p07_freeze as source
import p07_net as tr

MODELS = ("wide2", "wide6", "full", "gru", "naid")
SEED, LAYOUT, WARMUPS = 5101, 864208, 3


def gray(first, history, cal, iterations):
    """Same equations as calibrated_gray. Never execute unused iterations."""
    target = j.pad(cal[:3], (8, 4))
    strength = j.pad(cal[3:], (8, 4))
    reg = .5+strength
    center = target*strength/reg

    def update(z, _):
        r, jac = dyn.linearize(z, history)
        next_z = dyn.solve(z, r, jac, center, j.ones(96), reg, j.full(15, .75), j.ones(15))
        return next_z, None

    result = update(first, None)[0]
    if iterations == 6:
        result = jax.lax.scan(update, result, None, length=4)[0]
    return result


def setup(h):
    prepare = jax.jit(dyn.prepare)
    first = jax.jit(lambda x: dyn.prepare(x)[0])
    simulate = jax.jit(source.loop)
    solvers = {}
    for name in MODELS:
        if name.startswith("wide"):
            steps = int(name[-1])
            solve = jax.jit(lambda z, x, c, n=steps: gray(z, x, c, n))
            solvers[name] = lambda x, c, fn=solve: fn(first(x), x, c)
        else:
            init, infer = tr.network(tr.old.family(name))
            blob, _ = tr.read_model(name, SEED)
            w = serialization.from_bytes(init(jax.random.key(0), h[:1]), blob)
            weights = jax.block_until_ready(jax.device_put(w))
            mode = j.asarray(tr.parameters(name)[0])
            solve = jax.jit(lambda w, x, group, c, m, fn=infer:
                            fn(w, x[None], tuple(a[None] for a in group), c[None], m)[0][0])
            solvers[name] = lambda x, c, fn=solve, w=weights, m=mode: fn(w, x, prepare(x), c, m)
    return solvers, simulate


def timed(solver, simulate, observations, calibration, references, i):
    start = perf_counter_ns()
    # Include the host reads, transfers and final double precision choice.
    h = jax.device_put(observations[i].copy())
    c = jax.device_put(calibration[i//4].copy())
    ref = references[i].copy()
    target = jax.device_put(ref)
    z = solver(h, c)
    predictions = jax.device_get(simulate(z, h, target)[0])
    costs = np.sqrt(np.mean((predictions.astype(float)-ref)**2, axis=-1))
    choice = costs.argmin(axis=-1)
    elapsed = perf_counter_ns() - start
    assert predictions.shape == (2, 5, 200) and choice.shape == (2,)
    assert np.isfinite(predictions).all()
    return elapsed, predictions, choice


def read_reference(model, policy, ids, ledger):
    seed = 0 if model.startswith("wide") else SEED
    entry = ledger[model, policy, seed]
    with np.load(source.DEST/f"{policy}_{model}_{seed}.npz", allow_pickle=False) as f:
        y, choice = f["qhat"], f["choice"]
        assert sha256(y.astype("<f4").tobytes()).hexdigest() == entry["qhat_sha"]
        assert sha256(choice.astype("<i8").tobytes()).hexdigest() == entry["choice_sha"]
        return y[0, ids].copy(), choice[0, ids].copy()


def benchmark():
    assert jax.default_backend() == "gpu" and jax.config.jax_default_matmul_precision == "highest"
    h, ref = source.inputs()
    h, ref = h[:1024], ref[:1024]
    rng = np.random.default_rng(LAYOUT)
    ids = 16*np.arange(64) + rng.permutation(np.tile(np.arange(16), 4))
    records = tr.ck.read_rows("p07_manifest.csv")
    chosen = [records[i] for i in ids]
    assert len({a["parent_id"] for a in chosen}) == 64
    assert len({(a["source"], a["moving"], a["member"]) for a in chosen}) == 16
    assert all(sum((a["source"], a["moving"], a["member"]) ==
                   (b["source"], b["moving"], b["member"]) for a in chosen) == 4 for b in chosen)
    with np.load(tr.ROOT/"confirm_cal.npz", allow_pickle=False) as z:
        value = z["value"][0].astype("f")
    assert value.shape == (256, 6)
    assert np.array_equal(value.repeat(4, axis=0), tr.calibrations("confirm", "value")[0][:1024])
    calibrations = dict(value=value, zero=np.zeros_like(value))
    ledger = {(r["model"], r["policy"], int(r["seed"])): r for r in tr.ck.read_rows("p07_predictions.csv")}
    methods = [(m, p) for p in calibrations for m in MODELS]
    old = {k: read_reference(*k, ids, ledger) for k in methods}
    solvers, simulate = setup(h)
    for name, policy in methods:
        for i in ids[:WARMUPS]:
            timed(solvers[name], simulate, h, calibrations[policy], ref, i)
        print("Warm", name, policy, flush=True)

    times = {k: [] for k in methods}
    errors = {k: [] for k in methods}
    flips = {k: np.zeros(2, int) for k in methods}
    for rank, i in enumerate(ids):
        shift = rank % len(methods)
        for key in methods[shift:]+methods[:shift]:
            name, policy = key
            ns, y, choice = timed(solvers[name], simulate, h, calibrations[policy], ref, i)
            times[key].append(ns)
            target, picked = old[key]
            errors[key].append(np.max(np.abs(y-target[rank])))
            flips[key] += choice != picked[rank]

    rows = []
    for key in methods:
        name, policy = key
        ms = np.asarray(times[key])/1e6
        p50, p90, p95, p99 = np.quantile(ms, [.5, .90, .95, .99])
        row = dict(model=name, policy=policy, seed=0 if name.startswith("wide") else SEED,
                   iterations=6 if name=="wide6" else 2, device=jax.devices()[0].device_kind,
                   jax=jax.__version__, batch=1, parents=64, warmups=WARMUPS, horizon=200, candidates=10,
                   p50_ms=p50, p90_ms=p90, p95_ms=p95, p99_ms=p99, min_ms=ms.min(), max_ms=ms.max(),
                   mean_ms=ms.mean(), over_17ms=int(np.sum(ms>17.)), max_delta_rad=max(errors[key]),
                   delta_over_1e_5=int(np.sum(np.asarray(errors[key]) > 1.e-5)),
                   changed_pi=flips[key][0], changed_diff=flips[key][1], layout_seed=LAYOUT,
                   samples_ns=" ".join(map(str, times[key])))
        print(name, policy, "p50,p95,over17,max err,flips", p50, p95, row["over_17ms"],
              row["max_delta_rad"], flips[key], flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        rows = benchmark()
        with (tr.ck.OUT/"p07_latency.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        benchmark()
