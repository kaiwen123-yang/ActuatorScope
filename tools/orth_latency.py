"""AS-010OL. Synchronized batch throughput, no labels, one model at a time."""
import argparse
import csv
import hashlib
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from flax import serialization

import mm_physics as dyn
import orth_train as tr
from orth_freeze import inputs

ROOT = Path(__file__).resolve().parents[1]
BATCH, WARMUPS, SEED = 128, 2, 5101
MODELS = ("wide2", "wide6", "both", "decision", "gru", "naid")


def main(write):
    assert jax.default_backend() == "gpu" and jax.config.jax_default_matmul_precision == "highest"
    device = jax.devices()[0]
    h, p, ref = inputs()
    n = len(ref)
    assert n == 1536 and n % BATCH == 0
    rounds = n // BATCH
    initial = jax.jit(jax.vmap(lambda x: dyn.prepare(x)[0]))
    # Separate dispatches ensure each budget pays for every actual update.
    update = jax.jit(jax.vmap(lambda z, x: dyn.fixed(z, x, True)))
    forecast = jax.jit(jax.vmap(dyn.forecast))
    prepare = jax.jit(jax.vmap(dyn.prepare))
    zero = jax.device_put(np.zeros((BATCH, 6), np.float32))
    identity = np.broadcast_to(np.eye(4, dtype=np.float32), (BATCH, 4, 4)).copy()
    groups, params, reference = {}, {}, {}
    for model in MODELS:
        gray = model.startswith("wide")
        stem = f"{model}_{0 if gray else SEED}"
        with np.load(tr.BASE/"pred"/(stem+".npz"), allow_pickle=False) as src:
            reference[model] = (src["qhat"][0].copy(), src["choice"][0].copy())
        if not gray:
            family = tr.family(model)
            if family not in groups:
                init, network = tr.network(family)
                groups[family] = init(jax.random.key(0), h[:1]), jax.jit(network)
            path = tr.WEIGHTS/stem
            data = path.with_suffix(".msgpack").read_bytes()
            with np.load(path.with_suffix(".npz")) as info:
                assert str(info["sha"]) == hashlib.sha256(data).hexdigest()
            w = serialization.from_bytes(groups[family][0], data)
            params[model] = jax.block_until_ready(jax.device_put(w))

    def measure(model, batch):
        neural = not model.startswith("wide")
        sl = slice(batch*BATCH, (batch+1)*BATCH)
        start = time.perf_counter_ns()
        x = jax.device_put(h[sl])
        commands = jax.device_put(p[sl])
        if neural:
            features = jax.device_get(prepare(x))
        else:
            z = jax.block_until_ready(initial(x))
        jax.block_until_ready(commands)
        ready = time.perf_counter_ns()
        if neural and model != "decision":
            _, r, jac = features[:3]
            a = jac.astype(float)/(1+(r.astype(float)[:, :, None]/3.)**2)**.25
            q = tr.residual_projector(a, [8, 9, 10])[0].astype("f")
            projected = time.perf_counter_ns()
        else:
            q, projected = identity, ready
        if neural:
            run = groups[tr.family(model)][1]
            pred = run(params[model], x, features+(q,), commands, None, zero)[0]
        else:
            for _ in range(int(model[-1])-1):
                z = update(z, x)
            pred = forecast(z, x, commands)[0]
        result = jax.device_get(pred)
        predicted = time.perf_counter_ns()
        cost = np.sqrt(np.mean((result.astype(float)-ref[sl, None, :])**2, axis=-1))
        choice = cost.argmin(-1)
        end = time.perf_counter_ns()
        durations = (np.diff([start, ready, projected, predicted, end])/1e6).tolist()
        old, pick = reference[model]
        return durations+[(end-start)/1e6], np.max(np.abs(result-old[sl])), np.sum(choice != pick[sl])

    stats = {model: [] for model in MODELS}
    for model in MODELS:
        for _ in range(WARMUPS):
            measure(model, 0)
        print("warm", model, flush=True)
    for i in range(rounds):
        shift = i % len(MODELS)
        for model in MODELS[shift:]+MODELS[:shift]:
            stats[model].append(measure(model, i))
    rows = []
    for model in MODELS:
        values, errors, flips = zip(*stats[model])
        times = np.asarray(values)
        assert np.isfinite(times).all() and np.all(times[:, -1] > 0)
        assert np.allclose(times[:, :-1].sum(1), times[:, -1])
        gray = model.startswith("wide")
        row = dict(model=model, seed=0 if gray else SEED, iterations=int(model[-1]) if gray else 2,
                   device=device.device_kind, jax=jax.__version__, batch=BATCH, warmups=WARMUPS,
                   batches=rounds, histories=n, plans=9, horizon=200,
                   **dict(zip(("prepare_ms", "projection_ms", "predict_ms", "choose_ms", "batch_ms"),
                              np.median(times, axis=0))),
                   batch_min_ms=times[:, -1].min(), batch_max_ms=times[:, -1].max(),
                   amortized_ms=np.median(times[:, -1])/BATCH,
                   histories_per_s=1000*n/times[:, -1].sum(), max_angle_delta_rad=max(errors),
                   different_choices=sum(flips))
        print(row, flush=True)
        assert max(errors) < 1e-5, "batch calculation inconsistent with frozen predictions"
        rows.append(row)
    if write:
        with (ROOT/"results/orth_latency.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write results/orth_latency.csv")
    main(parser.parse_args().write)
