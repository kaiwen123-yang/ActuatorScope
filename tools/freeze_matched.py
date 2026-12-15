"""Freeze every plan and choice before loading calibration or confirmation targets."""
import argparse
import hashlib

from flax import serialization
import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve, toeplitz

import matched_axis as m
import causal_kernel as ck

P = m.PERIOD
HOLD = np.arange(200)//P*P


def fit_sampled_kernel(held_labels):
    """Refit AS-009K with the same held input as the neural models."""
    h = np.concatenate(ck.histories("train", P))
    p, y = m.training_pair(held_labels)
    p = p[:, :, HOLD]
    taps = []
    for start, b in ((0, 1), (100, 3)):
        pulse = .5*(p[:, b, start:]-p[:, b+1, start:])
        u = pulse.mean(0)
        assert np.max(np.abs(pulse-u)) < 1e-7
        x = toeplitz(np.r_[0., u[:-1]], np.zeros(len(u)-1))
        d = .5*(y[:, b, start:]-y[:, b+1, start:])
        taps.append(solve(x.T@x + 1e-5*np.eye(len(u)-1), x.T@d.T, assume_a="pos").T)
    taps = np.column_stack(taps)
    intercept = (y-ck.convolve(p-p[:, :, :1], taps)).mean(axis=1)
    anchor = np.tile(p[:, 0, 0], 2)
    # Match the eight measured frames retained when the first simulated token enters.
    design, orient = ck.design(h[:, 1:], anchor)
    targets = np.column_stack([(np.tile(intercept[:, 1:], (2, 1))-anchor[:, None])*orient[:, None],
                               np.tile(taps, (2, 1))])
    reg = ck.fit_kernel(design, targets)

    def predict(history, held, nominal):
        assert np.array_equal(held, held[:, :, HOLD])
        anchor = held[:, 0, 0]
        assert np.all(held[:, :, 0] == anchor[:, None])
        design, sign = ck.design(history[:, 1:], anchor)
        w = reg(design)
        path = np.column_stack([nominal[:, 0, 0], anchor[:, None]+sign[:, None]*w[:, :199]])
        target = path[:, None] + ck.convolve(held-held[:, :, :1], w[:, 199:])
        # Each block uses just the current held request and its past. Project the
        # synthetic within-block curve onto one held, bounded torque correction.
        output = nominal.copy()
        state = np.zeros((*held.shape[:2], 2), "f")
        for t in m.START:
            stop = min(t+P, 200)
            basis = m.MAP[:stop-t]
            free = state@basis[:, 0, :2].T
            influence = basis[:, 0, 2]
            desired = target[..., t:stop] - nominal[..., t:stop] - free
            u = np.clip((desired@influence)/(influence@influence), -.65, .65).astype("f")
            output[..., t:stop] += free + u[..., None]*influence
            state = state@basis[-1, :, :2].T + u[..., None]*basis[-1, :, 2]
        return output
    return predict


def inputs(split):
    data = loadmat(ck.LOCAL / "new_conditions" / (split+"_inputs.mat"),
                   variable_names=["past", "stress", "plan"])
    source = "transfer_manifest.csv" if split == "transfer" else "new_conditions_manifest.csv"
    records = [r for r in ck.read_rows(source) if r["split"] == split]
    for i, r in enumerate(records):
        assert int(r["local_column"]) == i+1
        for field in ("past", "stress", "plan"):
            a = data[field][:, i, :] if field == "plan" else data[field][:, :, i]
            assert ck.digest(a) == r[field+"_sha256"]
    h = np.concatenate([data[k][199-8*P::P, :6].transpose(2, 0, 1) for k in ("past", "stress")])
    return h, data["plan"].transpose(1, 2, 0)


def save(folder, name, pred, plans):
    n = len(plans)
    arr = np.asarray(pred).reshape(2, n, 9, 200)
    assert np.isfinite(arr).all()
    choices = ck.rms(arr.astype(float)-plans[None, :, :1].astype(float)).argmin(-1)
    path = folder/(name+".npz")
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(arr, z["qhat"])
            np.testing.assert_array_equal(choices, z["choice"])
    else:
        np.savez(path, qhat=arr, choice=choices)


def main(transfer, held_labels):
    output = ck.LOCAL / "matched17" if held_labels else m.OUT
    tag = "transfer" if held_labels else ("previous" if transfer else "matched")
    folds = ("transfer",) if transfer else ("cal", "confirm")
    if jax.default_backend() != "cpu" or jax.config.jax_default_matmul_precision != "highest":
        raise RuntimeError("Use JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest")
    net = m.official()
    template = m.init(net, 0)
    kernel = fit_sampled_kernel(held_labels)
    forward = jax.jit(lambda w, h, d, s, mode: m.rollout(net, w, h, d, s, mode))
    runs, checks = [], []
    for split in folds:
        folder = output / split
        folder.mkdir(exist_ok=True)
        h, plan = inputs(split)
        held, base, stamps = m.drive(h, np.tile(plan, (2, 1, 1)))
        save(folder, "driver_0", base, plan)
        k = kernel(h.astype(float), held, base)
        save(folder, "kernel_0", k, plan)
        # Perturb the last unsampled request, permute branches, and isolate a branch.
        ix = [0, 1, len(plan)-1, len(plan)]
        perturbed = held[ix, ::-1].copy()
        perturbed[:, :, -1] += .2
        held2, d2, s2 = m.drive(h[ix], perturbed)
        assert np.array_equal(held2, held[ix, ::-1]) and np.array_equal(d2, base[ix, ::-1])
        k2 = kernel(h[ix].astype(float), held2, d2)
        assert np.max(abs(k2-k[ix, ::-1])) < 1e-6
        for seed in m.SEEDS:
            vals = {}
            for mode, model in enumerate(m.MODELS):
                name = f"{model}_{seed}"
                data = (output/(name+".msgpack")).read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                with np.load(output/(name+".npz")) as log:
                    assert str(log["sha"]) == sha and log["trace"].shape == (m.STEPS, 2)
                    assert np.isfinite(log["trace"]).all()
                    if split == folds[0]:
                        runs.append(dict(model=model, seed=seed, params=int(log["params"]), steps=m.STEPS,
                                         seconds=float(log["seconds"]), initial_loss=float(log["trace"][0,0]),
                                         last_loss=float(log["trace"][-1,0]),
                                         last50_mean=float(log["trace"][-50:,0].mean()),
                                         max_preclip_norm=float(log["trace"][:,1].max()), sha256=sha))
                w = serialization.from_bytes(template, data)
                def run(a, b, c):
                    return np.asarray(forward(w, a, b, c, j.asarray(mode)))
                val = np.concatenate([run(h[i:i+32], base[i:i+32], stamps[i:i+32])
                                      for i in range(0, len(h), 32)])
                diff = abs(run(h[ix], d2, s2)-val[ix, ::-1]).max()
                single = abs(run(h[ix], d2[:, :1], s2[:, :1])-val[ix, -1:]).max()
                assert max(diff, single) < 1e-5, (diff, single)
                vals[model] = val.astype(float)
                save(folder, name, val, plan)
                checks.append(dict(split=split, model=model, seed=seed, histories=len(h),
                                   plans=9, drive_sha256=ck.digest(stamps), driver_q_sha256=ck.digest(base),
                                   permuted_peak_rad=diff, single_peak_rad=single))
                print(split, name, diff, single, flush=True)
            for name, f, g in (("kn", k, vals["paired"]), ("nk", vals["paired"], k.astype(float)),
                               ("kr", k, vals["residual"])):
                save(folder, f"{name}_{seed}", f[:, :1].astype(float)+(g-g[:, :1]), plan)
    if tag != "previous":
        ck.write_rows(tag+"_train.csv", runs)
    ck.write_rows(tag+"_drive.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true", help="Use the extra new parents")
    parser.add_argument("--held-labels", action="store_true", help="Use the held-label refits")
    args = parser.parse_args()
    if args.held_labels and not args.transfer:
        parser.error("--held-labels requires --transfer")
    main(args.transfer, args.held_labels)
