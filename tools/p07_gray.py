"""AS-P07B. Frozen wide2, offline inference only. No hardware or network access."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

if __package__:
    from . import mm_physics as dyn
else:
    import mm_physics as dyn

ROOT = Path(__file__).resolve().parents[1]
GAINS = np.array([0., .20, .40, .60, .85], dtype=np.float32)
FIELDS = ("q", "w", "iSense", "outer", "shaft", "ratio", "friction", "hz")


def second(z, h, cal):
    prior = j.pad(cal[:3], (8, 4))
    strength = j.pad(cal[3:], (8, 4))
    reg = .5+strength
    r, jac = dyn.linearize(z, h)
    return dyn.solve(z, r, jac, prior*strength/reg, j.ones(96), reg, j.full(15, .75), j.ones(15))


def simulate(z, h, ref):
    _, x, matrix, theta = dyn.history(z, h)
    a, v, q, w, _, current, _, outer, mem = x
    gap = dyn.loads(a, v, q, w, mem, theta[1], z[11:])[1]
    state = j.concatenate([j.stack([q, w, current, outer, 160*(a-q)+.28*(v-w)-gap]), theta])

    def branch(pi, gain):
        def advance(carry, inputs):
            x, pending, memory = carry
            tick, r = inputs
            update = tick % 17 == 0
            err = r-x[2]
            stored = j.where(pi, memory+err, err)
            signal = j.where(pi, err+.075*stored, err+.55*(err-memory))
            command = j.where(update, r+gain*signal, pending)
            nxt = dyn.step(x, pending, matrix, theta[1], z[11:])
            return (nxt, command, j.where(update, stored, memory)), nxt[2]
        init = (x, h[-1, 0], j.asarray(0., dtype=h.dtype))
        return jax.lax.scan(advance, init, (j.arange(200), ref))[1]

    both = jax.vmap(jax.vmap(branch, in_axes=(None, 0)), in_axes=(0, None))
    return both(j.array([True, False]), j.asarray(GAINS)), state


_initial = jax.jit(jax.vmap(lambda h: dyn.prepare(h)[0]))
_update = jax.jit(jax.vmap(second))
_roll = jax.jit(jax.vmap(simulate))


def _batch(history, reference, calibration):
    z = _update(_initial(history), history, calibration)
    y, state = jax.device_get(_roll(z, history, reference))
    if not np.isfinite(y).all() or not np.isfinite(state).all():
        raise ArithmeticError("nonfinite result from the two-step observer")
    costs = np.sqrt(np.mean((y.astype(float)-reference[:, None, None, :])**2, axis=-1))
    return y, state, costs.argmin(-1), 1000.*costs, np.asarray(z)


def predict(history, reference, calibration=None):
    """Receive-time history [120,6], reference [200], optional precomputed calibration [6]."""
    if calibration is None:
        calibration = np.zeros(6)
    h, r, c = (np.asarray(x, dtype=np.float32) for x in (history, reference, calibration))
    if (h.shape != (120, 6) or r.shape != (200,) or c.shape != (6,) or
            not all(np.isfinite(x).all() for x in (h, r, c))):
        raise ValueError("expected finite arrays [120,6], [200] and optional [6]")
    if np.any(h[:, 3] < 0) or not np.isin(h[:, 4], [0, 1]).all() or np.any(c[3:] < 0):
        raise ValueError("invalid packet ages, repeat flags or calibration precisions")
    y, state, choice, costs, _ = _batch(h[None], r[None], c[None])
    return dict(qhat=y[0], choice=choice[0], gain=GAINS[choice[0]], cost_mrad=costs[0],
                estimate=state[0], state_fields=np.array(FIELDS), gains=GAINS.copy(),
                families=np.array(["PI", "difference"]))


def _digest(x, dtype="<f4"):
    return sha256(np.asarray(x, dtype=dtype).tobytes()).hexdigest()


def verify(both):
    from scipy.io import loadmat
    folder = ROOT/"local/p07"
    with (ROOT/"results/p07_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        ledger = {r["policy"]: r for r in csv.DictReader(f) if r["model"] == "wide2"}
    x = loadmat(folder/"confirm_inputs.mat", variable_names=["past", "stress", "ref"])
    h = np.concatenate([x[k][-120:, :6].transpose(2, 0, 1) for k in ("past", "stress")]).astype("f")
    r = np.tile(x["ref"].T, (2, 1)).astype("f")
    with np.load(folder/"confirm_cal.npz", allow_pickle=False) as data:
        value = data["value"].reshape(-1, 6).repeat(4, axis=0).astype("f")
    assert h.shape == (2048, 120, 6) and r.shape == (2048, 200) and value.shape == (2048, 6)
    hashes = {name+"_sha256": sha256((ROOT/f"tools/{name}.py").read_bytes()).hexdigest()
              for name in ("p07_gray", "mm_physics", "joint_dynamics")}
    rows = []
    devices = [jax.devices("gpu")[0], jax.devices("cpu")[0]] if both else [jax.devices()[0]]
    for dev in devices:
        with jax.default_device(dev):
            assert _initial(h[:1]).device.platform == dev.platform
            for mode, cal in (("zero", np.zeros_like(value)), ("value", value)):
                print("Verifying", dev.platform, mode, flush=True)
                with np.load(folder/"pred"/f"{mode}_wide2_0.npz", allow_pickle=False) as old:
                    y0 = old["qhat"].reshape(-1, 2, 5, 200)
                    x0 = old["estimate"].reshape(-1, 8)
                    k0, z0 = old["choice"].reshape(-1, 2), old["z"]
                assert _digest(y0) == ledger[mode]["qhat_sha"]
                assert _digest(k0, "<i8") == ledger[mode]["choice_sha"]
                assert _digest(z0) == ledger[mode]["latent_sha"]
                parts = [_batch(h[i:i+128], r[i:i+128], cal[i:i+128]) for i in range(0, len(h), 128)]
                y, state, k, _, z = [np.concatenate(group) for group in zip(*parts)]
                assert np.array_equal(y[:, 0, 0], y[:, 1, 0])
                assert np.all(y[..., 0] == y[:, :1, :1, 0])
                # Also exercise the single-history public API on both observation profiles.
                ix = [0, 5, 10, 15, 1024, 1029, 1034, 1039]
                one = [predict(h[i], r[i], None if mode=="zero" else cal[i]) for i in ix]
                diff = y.astype(float)-y0
                row = dict(device=dev.platform, hardware=dev.device_kind, jax=jax.__version__,
                           mode=mode, batch=128, histories=len(y), choices=k.size,
                           max_q_rad=np.max(np.abs(diff)), rms_q_rad=np.sqrt(np.mean(diff**2)),
                           changed_pi=np.sum(k[:, 0]!=k0[:, 0]), changed_diff=np.sum(k[:, 1]!=k0[:, 1]),
                           max_z_abs=np.max(np.abs(z-z0)), **{"max_"+key+"_abs": v for key, v in
                           zip(FIELDS, np.max(np.abs(state-x0), axis=0))},
                           single_n=len(ix), single_max_q_rad=np.max(np.abs(
                               np.stack([a["qhat"] for a in one])-y0[ix])),
                           single_changed=np.sum(np.stack([a["choice"] for a in one])!=k0[ix]),
                           qhat_sha256=_digest(y), reference_qhat_sha256=_digest(y0),
                           choice_sha256=_digest(k, "<i8"), **hashes)
                print(row["max_q_rad"], row["rms_q_rad"], row["changed_pi"], row["changed_diff"],
                      row["single_max_q_rad"], row["single_changed"], flush=True)
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path, help="NPZ containing history and reference")
    mode.add_argument("--verify", action="store_true", help="replay both frozen calibration modes")
    parser.add_argument("--calibration", type=Path, help="optional NPY with six values")
    parser.add_argument("--output", type=Path, help="new NPZ output, never overwrite")
    parser.add_argument("--both", action="store_true", help="verify on GPU and CPU")
    parser.add_argument("--write", action="store_true", help="publish verification table locally")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    if args.verify:
        if not __debug__ or args.input or args.calibration or args.output:
            parser.error("verification requires assertions enabled and no inference input")
        rows = verify(args.both)
        if args.write:
            with (ROOT/"results/p07_gray.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    else:
        if not args.output or args.both or args.write:
            parser.error("use --input and --output for inference")
        cal = np.load(args.calibration, allow_pickle=False) if args.calibration else None
        with np.load(args.input, allow_pickle=False) as src:
            result = predict(src["history"], src["reference"], cal)
        with args.output.open("xb") as f:
            np.savez(f, **result)
        print("PI and difference gains", result["gain"])


if __name__ == "__main__":
    main()
