"""AS-P07A. Choose an equal-budget probe before accessing any probe suffix.
Task access is limited to the known position reference. No response labels.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from scipy.io import loadmat
from scipy.special import ndtr

import joint_dynamics as base
import mm_physics as dyn
from orth_active import fit, residual, signals, calibrate

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local"
OUT = LOCAL / "p07"
RESULTS = ROOT / "results"
POLICIES = ("value", "fixed", "random", "info")
MENU = "f6ddc32c74e7510e82d8345569682c7db3a3e38979fe99b3aab2b3b5d5753302"
H = 68


def proxy_cost(z, ref, gains, family, velocity):
    """Hypothetical motion at the cut. No member of the actual task is read."""
    matrix = base.transition(.77+.27*z[0], 210.+65.*z[2])
    friction = 1.+.2*z[1]
    correction = j.r_[z[3:], j.zeros(1)]
    x = j.array([ref[0], velocity, ref[0], velocity, 0., 0., 0., 0., 0.])

    def controller(k):
        def step(carry, inputs):
            state, pending, memory = carry
            t, r = inputs
            e = r-state[2]
            if family == "pi":
                new_memory = memory+e
                feedback = e+.075*new_memory
            elif family == "diff":
                feedback, new_memory = e+.55*(e-memory), e
            else:
                feedback, new_memory = e, memory
            update = t%17 == 0
            issued = j.where(update, r+k*feedback, pending)
            nxt = dyn.step(state, pending, matrix, friction, correction)
            return (nxt, issued, j.where(update, new_memory, memory)), nxt[2]
        _, q = jax.lax.scan(step, (x, ref[0], j.asarray(0.)), (j.arange(200), ref))
        return j.sqrt(j.mean((1000.*(q-ref))**2)+1e-8)

    return jax.vmap(controller)(gains)


def potential(z, ref, train):
    gains = j.asarray([-.25, 0., .25, .50, .75] if train else [0., .20, .40, .60, .85])
    def fn(theta):
        def per_velocity(v):
            if train:
                return proxy_cost(theta, ref, gains, "p", v)[None, :]
            return j.stack([proxy_cost(theta, ref, gains, family, v) for family in ("pi", "diff")])
        costs = jax.vmap(per_velocity)(j.asarray([-.75, 0., .75]))
        return costs, costs
    return jax.jacfwd(fn, has_aux=True)(z)


def geometry(history, commands):
    z = fit(history)
    r = residual(z, history)
    jac = jax.jacfwd(residual)(z, history)
    def suffix(u):
        return jax.jacfwd(signals)(z, u).reshape(240, 2, 6)
    return z, r, jac, jax.vmap(suffix)(commands)


def batch(fn, *items):
    results = [jax.device_get(fn(*(x[i:i+64] for x in items))) for i in range(0, len(items[0]), 64)]
    return tuple(np.concatenate(x) for x in zip(*results))


def scores(prefix, commands, ref, train):
    n = prefix.shape[1]
    assert prefix.shape == (2, n, H, 6) and commands.shape == (4, 240) and ref.shape == (n, 200)
    pre = prefix.reshape(-1, H, 6)
    first = jax.jit(jax.vmap(lambda h: geometry(h, j.asarray(commands))))
    z, r, J, paths = batch(first, pre)
    # Prefix likelihood uses distinct packets aligned to source time.
    J, r, paths = (a.astype(float) for a in (J, r, paths))
    gram = (J.swapaxes(-1, -2)/np.sqrt(1+(r[:, None]/3)**2)) @ J + .05*np.eye(6)
    before = np.linalg.inv(gram)
    # Predict incremental information from proposed suffixes. Use only elapsed
    # prefix arrival statistics, never a realized suffix packet or its clock.
    age = np.rint(np.median(pre[..., 3], axis=1)*1000)
    keep = ((np.arange(240)[None, :] >= H) & (np.arange(240)[None, :] < 240-age[:, None]))
    rate = 1.-pre[..., 4].mean(1, dtype=float)
    extra = np.einsum("bktci,bktcj,bt->bkij", paths, paths, keep*rate[:, None], optimize=True)
    after = np.linalg.inv(gram[:, None]+extra)
    full = paths.reshape(2*n, 4, -1, 6)
    # Same full-menu conditional friction information as the earlier policy.
    info = -np.log(np.linalg.inv(full.swapaxes(-1, -2) @ full+.05*np.eye(6))[..., 1, 1])
    print("prefix and candidate information ready", train, z.shape, flush=True)
    derivative = jax.jit(jax.vmap(lambda a, b: potential(a, b, train)))
    jac, costs = batch(derivative, z, np.tile(ref, (2, 1)))
    jac, costs = jac.astype(float), costs.astype(float)
    best = costs.argmin(-1, keepdims=True)
    gaps = costs-costs.min(-1, keepdims=True)
    slopes = jac-np.take_along_axis(jac, best[..., None], axis=-2)
    variance = np.einsum("bvgki,baij,bvgkj->bavgk", slopes, before[:, None]-after, slopes,
                         optimize=True)
    assert variance.min() > -1e-7 and np.isfinite(variance).all()
    sd = np.sqrt(np.maximum(variance, 0.))
    d = gaps[:, None]
    t = d/np.maximum(sd, 1e-14)
    improvement = sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)-d*ndtr(-t)
    # Best single challenger per hypothetical state/controller family.
    value = np.maximum(0., improvement).max(-1).mean((2, 3))
    assert np.isfinite(value).all() and np.isfinite(info).all()
    return value.reshape(2, n, 4), info.reshape(2, n, 4)


def task_reference(split):
    train = split == "train"
    path = LOCAL/"mismatch/train_inputs.mat" if train else OUT/"confirm_inputs.mat"
    name = "plan" if train else "ref"
    raw = loadmat(path, variable_names=[name])[name]
    a = (raw[:, :, 0] if train else raw).T
    n = 192 if train else 256
    assert a.shape == (4*n, 200) and np.array_equal(a, np.repeat(a[::4], 4, axis=0))
    return a[::4].copy()


def lock(path, values):
    if path.exists():
        with np.load(path, allow_pickle=False) as stored:
            assert set(stored.files) == set(values)
            for k, v in values.items():
                np.testing.assert_array_equal(v, stored[k])
    else:
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, **values)
        tmp.replace(path)


def process(split):
    train = split == "train"
    n = 192 if train else 256
    file = LOCAL/"orth/train_equal.mat" if train else OUT/"confirm_probes.mat"
    raw = loadmat(file, variable_names=["plan"])["plan"]
    assert sha256(raw.astype("<f4").tobytes(order="F")).hexdigest() == MENU
    plan = raw.T.copy()
    prefix = np.stack([loadmat(file, variable_names=[key])[key][:H, :6, :, 0].transpose(2, 0, 1).copy()
                       for key in ("past", "stress")])
    ref = task_reference(split)
    value, info = scores(prefix, plan, ref, train)
    if train:
        fixed = int(value.mean((0, 1)).argmax())
    else:
        with np.load(OUT/"train_ids.npz", allow_pickle=False) as stored:
            fixed = int(stored["fixed"][0, 0])
    rng = np.random.default_rng(864101 if train else 864102)
    random = rng.permutation(np.tile(np.arange(4), 24 if train else 16)).repeat(2 if train else 4)
    policies = dict(value=value.argmax(-1), fixed=np.full((2, n), fixed),
                    random=np.tile(random, (2, 1)), info=info.argmax(-1))
    ids = {k: v.astype(np.int32) for k, v in policies.items()}
    lock(OUT/f"{split}_ids.npz", ids)
    print("FROZEN", split, {k: np.bincount(v.ravel(), minlength=4) for k, v in ids.items()}, flush=True)
    # No post-prefix observations are indexed before all four choices are locked.
    selected = []
    for v, key in enumerate(("past", "stress")):
        traces = loadmat(file, variable_names=[key])[key].transpose(2, 3, 0, 1)
        selected.append(np.stack([traces[np.arange(n), ix[v], :, :6] for ix in ids.values()]))
    obs = np.stack(selected, axis=1)
    assert np.all(obs[..., :H, :] == prefix[None]) and np.isfinite(obs).all()
    # Compute an identical estimate only once per view, group and chosen ID.
    key = np.stack(list(ids.values()))+4*np.arange(2*n).reshape(1, 2, n)
    _, first, inverse = np.unique(key.ravel(), return_index=True, return_inverse=True)
    chosen = obs.reshape(-1, 240, 6)[first]
    fn = jax.jit(jax.vmap(calibrate))
    pad = (-len(chosen))%64
    all_cal, cost = batch(fn, np.pad(chosen, ((0, pad), (0, 0), (0, 0)), mode="edge"))
    values = all_cal[inverse].reshape(4, 2, n, 6)
    assert np.isfinite(values).all()
    result = {}
    for i, k in enumerate(POLICIES):
        result[k] = values[i]
        result[k+"_ids"] = ids[k]
    lock(OUT/f"{split}_cal.npz", result)
    print("CALIBRATED", split, values.shape, flush=True)
    logs = []
    for i, k in enumerate(POLICIES):
        for v, view in enumerate(("nominal", "stress")):
            ix = ids[k][v]
            logs.append(dict(split=split, policy=k, view=view, groups=n,
                             **{f"probe{a}": int((ix==a).sum()) for a in range(4)},
                             modeled_gain_mrad=value[v, np.arange(n), ix].mean(),
                             conditional_info=info[v, np.arange(n), ix].mean(),
                             calibration_cost=cost[inverse].reshape(4, 2, n)[i, v].mean(),
                             choices_sha=sha256(ix.astype("<i4").tobytes()).hexdigest(),
                             estimate_sha=sha256(values[i, v].astype("<f4").tobytes()).hexdigest()))
    path = RESULTS/f"p07_active_{split}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(logs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "confirm"])
    OUT.mkdir(parents=True, exist_ok=True)
    process(parser.parse_args().split)
