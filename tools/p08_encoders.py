"""AS-P08E. Frozen P07 estimators, one state per history and five open-loop plans.

Pre-score step. Reads P08 input matrices only, no responses or later telemetry.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "local/p08"
CACHE = BASE / "encoders"
LOCK = ROOT / "results/p08_encoders_lock.csv"
PANELS = (("development", "", 768), ("challenge", "challenge_", 128))
MODELS = ("full", "gru", "naid")
SEEDS = (5101, 5102, 5103)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(a):
    return sha256(np.asarray(a, "<f4").tobytes(order="C")).hexdigest()


def inputs():
    rows = []
    for split, prefix, n in PANELS:
        data = loadmat(BASE / f"{prefix}inputs.mat", variable_names=["past", "plans"])
        h = data["past"][-120:, :6].transpose(2, 0, 1).copy()
        p = data["plans"].transpose(2, 1, 0).copy()
        require(h.shape == (n, 120, 6) and p.shape == (n, 5, 200), split)
        require(h.dtype == p.dtype == np.float32, "input precision")
        require(np.isfinite(h).all() and np.isfinite(p).all(), "nonfinite inputs")
        require(np.isin(h[:, :, 4], [0, 1]).all() and (h[:, :, 3] >= 0).all(), "packets")
        np.testing.assert_array_equal(p, p[..., np.arange(200)//17*17])
        np.testing.assert_array_equal(p[:, 3:, :102], np.repeat(p[:, :1, :102], 2, axis=1))
        rows.append((h, p))
    return tuple(np.concatenate(a) for a in zip(*rows))


def model_ids():
    with (ROOT / "results/p07_training.csv").open(encoding="utf-8") as f:
        known = {(r["model"], int(r["seed"])): r for r in csv.DictReader(f)}
    yield "wide2", 0, ""
    for model in MODELS:
        for seed in SEEDS:
            row = known[model, seed]
            require(row["updates"] == "400" and row["batch"] == "16", "training budget")
            require(row["sample_sha"] == known["full", seed]["sample_sha"], "training samples")
            yield model, seed, row["weights_sha"]


def estimated(h):
    import jax
    import jax.numpy as j
    from flax import serialization
    import p07_net as tr
    import mm_physics as dyn
    from mm_freeze import batches

    require(jax.config.jax_default_matmul_precision == "highest" and not jax.config.jax_enable_x64,
            "use highest matmul precision, float32 inputs")
    print("backend", jax.default_backend(), "preparing", len(h), flush=True)
    prep = tr.mm.prepare(h)
    cal = np.zeros((len(h), 6), np.float32)
    previous = None
    for name, seed, sha in model_ids():
        if name == "wide2":
            # With all calibration precisions zero this is P07's second gray-box solve.
            gray = jax.jit(jax.vmap(dyn.fixed))
            z, = batches(lambda a, b: (gray(a, b),), prep[0], h)
        else:
            if previous != name:
                init, infer = tr.network(tr.old.family(name))
                template = init(jax.random.key(0), h[:1])
                fn = jax.jit(infer)
                previous = name
            buf, row = tr.read_model(name, seed)
            require(row["weights_sha"] == sha == sha256(buf).hexdigest(), "weight lock")
            w = serialization.from_bytes(template, buf)
            mode = j.asarray(tr.parameters(name)[0])

            def solve(b, c, *pre):
                fit, _, diagnostic = fn(w, b, pre, c, mode)
                return fit, diagnostic

            z, diag = batches(solve, h, cal, *prep)
            require(np.isfinite(diag).all(), "invalid network output")
        yield name, seed, sha, z


def row_for(split, name, seed, weight, h, p, vals):
    n = len(h)
    sizes = {"qhat": (n, 5, 200), "z": (n, 15), "estimate": (n, 8)}
    for k, shape in sizes.items():
        a = vals[k]
        require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), k)
    q = vals["qhat"]
    require(np.all(q[:, :, 0] == q[:, :1, 0]), "first update")
    require(np.all(q[:, 3:, :103] == q[:, :1, :103]), "late prefix")
    return dict(split=split, model=name, seed=seed, policy="zero", histories=n, branches=5*n,
                prefix_max_rad=0, weight_sha=weight, history_sha=digest(h), plans_sha=digest(p),
                latent_sha=digest(vals["z"]), estimate_sha=digest(vals["estimate"]), qhat_sha=digest(q))


def freeze(h, p):
    import jax
    import mm_physics as dyn
    from mm_freeze import batches

    CACHE.mkdir(parents=True, exist_ok=True)
    forecast = jax.jit(jax.vmap(dyn.forecast))
    reverse = p[:, ::-1].copy()
    reverse[:, :, -1] += .125  # Outside the output horizon with one tick pending.
    rows = []
    for name, seed, sha, z in estimated(h):
        q, state, residual = batches(forecast, z, h, p)
        check = batches(forecast, z, h, reverse)[0]
        require(np.isfinite(residual).all(), "invalid history fit")
        np.testing.assert_array_equal(check[:, ::-1], q)
        start = 0
        for split, _, n in PANELS:
            ix = slice(start, start+n)
            vals = dict(qhat=q[ix], estimate=state[ix], z=z[ix])
            row = row_for(split, name, seed, sha, h[ix], p[ix], vals)
            row["backend"] = jax.default_backend()
            row["permutation_last_max_rad"] = 0
            path = CACHE / f"{split}_{name}_{seed}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as cached:
                    for k, a in vals.items():
                        np.testing.assert_array_equal(a, cached[k])
            else:
                np.savez(path, **vals)
            rows.append(row)
            start += n
        print(name, seed, "frozen", flush=True)
    require(len(rows) == 20, "incomplete forecast")
    if not LOCK.exists():
        with LOCK.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return rows


def check_lock(h, p, recomputed=None):
    with LOCK.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    count = 0
    for name, seed, sha in model_ids():
        start = 0
        for split, _, n in PANELS:
            ix = slice(start, start+n)
            with np.load(CACHE / f"{split}_{name}_{seed}.npz", allow_pickle=False) as cache:
                vals = {k: cache[k] for k in cache.files}
            actual = row_for(split, name, seed, sha, h[ix], p[ix], vals)
            require(all(str(v) == rows[count][k] for k, v in actual.items()), "cache changed")
            if recomputed is not None:
                require({k: str(v) for k, v in recomputed[count].items()} == rows[count], "lock mismatch")
            count += 1
            start += n
    require(count == len(rows) == 20, "row count")
    print(count, "artifacts verified. SHA-256", sha256(LOCK.read_bytes()).hexdigest())


def check_wide():
    parts = []
    for split, _, n in PANELS:
        with np.load(CACHE / f"{split}_wide2_0.npz", allow_pickle=False) as data:
            parts.append(data["qhat"])
    with np.load(BASE / "nominal_prediction.npz", allow_pickle=False) as data:
        wide = data["wide"]
    np.testing.assert_array_equal(np.concatenate(parts), wide)
    print("Matched", wide.size, "wide2 output samples across independent predictors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Generate missing predictions and lock")
    parser.add_argument("--check-wide", action="store_true", help="Compare with P08W wide2 only")
    args = parser.parse_args()
    history, plans = inputs()
    check_lock(history, plans, freeze(history, plans) if args.freeze else None)
    if args.check_wide:
        check_wide()
