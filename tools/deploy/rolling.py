"""AS-P11R. Offline MPC on L1 validation parents with trained causal readouts.

Only Plant holds hidden parameters, cut states and unreceived telemetry.
Models use fixed candidate physics from their past fit, rank and update
evidence after the *executed* prefix only. All units are SI until scoring.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_fork import load_model
from p11_family import WORK, H, P0, load, simulate, digest as file_sha
from p11_physics import select, refine, history, norm
from study import atomic, digest, encode, heartbeat

SEEDS = (5101, 5102, 5103)
HZ = 200
STEP = 17
AXES = (0, 3, 4, 15)
SCALE = np.array([.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])
SENSOR = np.array([.0006, .08])
M = 4
TICKS = np.arange(0, HZ, STEP)
HERE = Path(__file__).resolve().parent


def extend(arr, terminal, t):
    """A known terminal hold fills the unscored tail of the 200 ms horizon."""
    if not t:
        return arr
    end = np.broadcast_to(terminal, (*arr.shape[:-1], t))
    return np.concatenate([arr[..., t:], end], axis=-1)


def receipt(i):
    rng = np.random.default_rng([111216, 2, 512+i//8, (i % 8)//2])
    source = np.maximum.accumulate(np.arange(HZ)-rng.integers(1, 4, HZ))
    stale = np.diff(source, prepend=-1) == 0
    stale[:3] = True
    stale[3] = False
    noise = rng.normal(0., .15, (HZ, 2))
    return source, stale, noise


class Plant:
    """A single continuation per distinct executed prefix, no counterfactual update."""
    def __init__(self, offset, n):
        with np.load(WORK / "validation.npz", allow_pickle=False) as f:
            self.p = f["params"][offset:offset+n]
            self.x = f["cut"][offset:offset+n]
        self.source, self.stale, self.noise = map(np.stack, zip(*(receipt(i)
                                                      for i in range(offset, offset+n))))
        self.sensor = np.zeros((n, 3, 2))

    def step(self, old, row, t, plan, gain, previous):
        y, new, tr = simulate(self.x[old], self.p[row], plan[:, None], gain[:, None], True)
        self.x = new[:, 0]
        size = plan.shape[1]
        # Only the actuator-side angle/current enter the incoming packets.
        all_sensor = np.concatenate([self.sensor[old], tr[:, 0, :, :2]], axis=1)
        self.sensor = all_sensor[:, -3:].copy()
        stamp = self.source[row, t:t+size]
        held = self.stale[row, t:t+size]
        local = stamp - t + 3
        ticks = np.arange(t, t+size)
        assert (stamp < ticks).all() and (local >= 0).all()
        measured = all_sensor[np.arange(len(row))[:, None], local]
        quant = previous[:, 6, None]
        units = quant[:, :, None] * np.array([1., 100.])
        eps = self.noise[row[:, None], stamp.clip(0)]
        observed = np.rint(measured / units + eps) * units
        if t == 0:
            observed[:, :3] = previous[:, None, [1, 5]]
        angle, current = observed.transpose(2, 0, 1)
        velocity = np.diff(angle, axis=1, prepend=previous[:, 1:2])*1000.
        known = np.broadcast_to(previous[:, 7, None], angle.shape)
        age = np.where(known == 1, ticks-stamp, 2.)
        features = np.stack([plan, angle, velocity, age*.001, held, current,
                             np.broadcast_to(quant, angle.shape), known], axis=-1)
        return features, y[:, 0]


def initial(rx):
    """Fit the four causal hypotheses and their four finite-difference copies."""
    n = len(rx)
    p = select(rx, "known", M).reshape(n, M, 16)
    p[:, 0] = refine(rx, p[:, 0])
    p5 = np.repeat(p[:, :, None], 5, axis=2)
    for j, axis in enumerate(AXES, 1):
        p5[:, :, j, axis] += .002 * P0[axis]
    x, _, all_r = history(np.repeat(rx, M*5, axis=0), p5.reshape(-1, 16))
    r = all_r.reshape(n, M, 5, H, 2)
    score = norm(r[:, :, 0].reshape(-1, H, 2)).reshape(n, M)
    A = ((r[:, :, 1:]-r[:, :, :1])/.002).transpose(0, 1, 3, 4, 2)
    return p5, dict(state=x.reshape(n, M, 5, 19), rx=rx[:, -120:], prior=score,
                    A=A[:, :, -120:], innovation=r[:, :, 0, -120:],
                    sensors=np.zeros((n, M, 5, 3, 2)))


def branches(state, p, plan, gain):
    """Recreate p11_physics.tape from estimated states after the selected prefix."""
    n = len(state)
    u = np.repeat(plan, M, axis=0)
    g = np.repeat(gain, M, axis=0)

    def forward(j, trace):
        return simulate(state[:, :, j].reshape(-1, 19), p[:, :, j].reshape(-1, 16),
                        u, g, trace=trace)

    base, _, tr = forward(0, True)
    z = tr[:, :, ::10]
    events = np.stack([z[..., 0]*10, z[..., 1]/4, z[..., 5]/8,
                       (z[..., 4]-abs(z[..., 3]))/3, z[..., 6], (z[..., 0]-z[..., 2])*100,
                       z[..., 7]*5, z[..., 8]/8], -1)
    del tr, z
    B = np.stack([1000*(forward(j, False)[0]-base)[:, :, ::10]/.002
                  for j in range(1, 5)], axis=-1)
    return base.reshape(n, M, 7, HZ), events.reshape(n, M, 7, 20, 8), B.reshape(n, M, 7, 20, 4)


def append(cache, p5, old, actual_rx, gain, elapsed):
    """Only selected policies continue. Drop expired slots and preserve time origins."""
    size = actual_rx.shape[1]
    n = len(old)
    states = cache["state"][old].reshape(-1, 19)
    u = np.repeat(actual_rx[:, None, :, 0], M*5, axis=0)
    g = np.repeat(gain[:, None], M*5, axis=0)
    _, nxt, trace = simulate(states, p5.reshape(-1, 16), u, g, trace=True)
    predicted = trace[:, 0, :, :2].reshape(n, M, 5, size, 2)
    sensors = np.concatenate([cache["sensors"][old], predicted], axis=3)
    # Source time is exact only where the device provides it. Otherwise
    # the estimator sees the 2 ms proxy; never reveal the true source index.
    slots = np.arange(size) + 3 - np.rint(actual_rx[:, :, 3]*1000).astype(int)
    assert slots.min() >= 0 and slots.max() < size+3
    estimate = np.take_along_axis(sensors, slots[:, None, None, :, None], axis=3)
    observed = actual_rx[:, :, [1, 5]]
    residual = (estimate - observed[:, None, None])/SENSOR
    residual = np.where(actual_rx[:, None, None, :, 4, None] == 0, residual, 0.)
    A = ((residual[:, :, 1:]-residual[:, :, :1])/.002).transpose(0, 1, 3, 4, 2)
    # The original objective normalizes by all slots, including held zeros.
    prior = ((H+elapsed) * cache["prior"][old] + size *
             norm(residual[:, :, 0].reshape(-1, size, 2)).reshape(n, M))/(H+elapsed+size)

    def window(name, addition, axis):
        return np.concatenate([np.take(cache[name][old], np.arange(size, 120), axis=axis),
                               addition], axis=axis)
    return dict(state=nxt.reshape(n, M, 5, 19), prior=prior,
                innovation=window("innovation", residual[:, :, 0], 2),
                A=window("A", A, 2), rx=window("rx", actual_rx, 1),
                sensors=sensors[:, :, :, -3:].copy())


@torch.inference_mode()
def neural(net, obs, owner, y, events, B, elapsed, blind, initial_scores):
    rx = obs["rx"][owner]
    prior = obs["prior"][owner]
    if blind and elapsed:
        # Keep only known emitted setpoints. Hide every later measurement
        # and its innovations and keep the initial four mechanism scores.
        rx = rx.copy()
        rx[:, -elapsed:, 1:] = 0.
        rx[:, -elapsed:, 4] = 1.
        prior = initial_scores
    data = (rx, np.zeros((len(rx), 80)), obs["state"][owner, :, 0]/SCALE, prior,
            obs["innovation"][owner], obs["A"][owner], B[owner], events[owner], y[owner]*1000)
    x = tuple(torch.from_numpy(np.ascontiguousarray(a, np.float32)) for a in data)
    return net(*x)[0].numpy().astype(np.float64)*.001


def decisions(obs, owner, y, events, B, ref, t, models, names, initial_scores):
    result = np.zeros(owner.shape, dtype=int)
    for col, key in enumerate(names):
        groups = owner[:, col]
        if key == "anchor":
            continue
        if key == "G0":
            j = np.mean((y[groups, 0]-ref[:, None])**2, axis=-1)
        elif key == "bank4":
            v = obs["prior"][groups]
            w = np.exp(-.5*(v-v.min(1, keepdims=True)))
            w /= w.sum(1, keepdims=True)
            j = np.sum(w[:, :, None]*np.mean((y[groups]-ref[:, None, None])**2, axis=-1)**.5, 1)
        else:
            model = models[key.removesuffix("_blind")]
            q = neural(model, obs, groups, y, events, B, t, key.endswith("_blind"), initial_scores)
            j = np.mean((q-ref[:, None])**2, axis=-1)
        if not np.isfinite(j).all():
            raise FloatingPointError(key)
        result[:, col] = np.argmin(j, axis=1)
    return result


def split(owner, actions, plan, gains):
    """Merge exactly equal executed prefixes. Never merge on similar observations."""
    rows = np.arange(len(owner))[:, None]
    u, g = plan[rows, actions], gains[rows, actions]
    assert (u == u[:, :, :1]).all()
    keys = np.stack([owner, u[:, :, 0], g], axis=-1).reshape(-1, 3)
    _, idx, inv = np.unique(keys, return_index=True, return_inverse=True, axis=0)
    return inv.reshape(owner.shape), owner.ravel()[idx], idx // owner.shape[1], actions.ravel()[idx]


def execute(offset, data, models, names, reference):
    n = len(data["rx"])
    p5, obs = initial(data["rx"])
    plant = Plant(offset, n)
    initial_scores = obs["prior"].copy()
    row = np.arange(n)
    owner = np.repeat(row[:, None], len(names), axis=1)
    commands, response, counts = [], [], []
    goal = data["ref"]
    for t in TICKS:
        count = min(STEP, HZ-t)
        plan = extend(data["plan"], goal[:, None, -1:], t)
        ref = extend(goal, goal[:, -1:], t)
        y, events, B = branches(obs["state"], p5[row], plan[row], data["gain"][row])
        if t == 0:
            np.testing.assert_array_equal(y.astype(np.float32), reference[offset:offset+n, :M])
        action = decisions(obs, owner, y, events, B, ref, t, models, names, initial_scores)
        if t == 0:
            for j, name in enumerate(names):
                if name.endswith("_blind"):
                    np.testing.assert_array_equal(action[:, j], action[:, names.index(name[:-6])])
        owner, old, row, selected = split(owner, action, plan[:, :, :count], data["gain"])
        u = plan[row, selected, :count]
        g = data["gain"][row, selected]
        rx, actual = plant.step(old, row, t, u, g, obs["rx"][old, -1])
        if t+count < HZ:
            obs = append(obs, p5[row], old, rx, g, t)
        commands.append(action)
        response.append(actual[owner])
        counts.append(len(row))
    return dict(choice=np.stack(commands, -1), trajectory=np.concatenate(response, -1),
                groups=np.array(counts))


def models_and_ids(root, steps, seeds):
    models = {}
    hashes = {}
    for seed in seeds:
        for family in ("fork", "transformer"):
            key = f"{family}_{seed}"
            model, done = load_model(root / f"{key}_{steps}")
            if done["seed"] != seed or done["updates"] != steps or done["model"] != family:
                raise ValueError("wrong training run")
            models[key] = model
            hashes[key] = done["outputs"]["best.pt"]
    names = ["anchor", "G0", "bank4", *models, *(f"fork_{seed}_blind" for seed in seeds)]
    return models, hashes, names


def run(cfg):
    if cfg.parents not in (4, 128):
        raise ValueError("only the 4-parent pilot and full validation are supported")
    torch.set_num_threads(1)
    models, hashes, names = models_and_ids(cfg.train, cfg.steps, cfg.seeds)
    raw = load("validation")
    metadata = json.loads((WORK / "validation_physics.done").read_bytes())
    if metadata["output"] != file_sha(WORK/"validation_physics.npz"):
        raise ValueError("damaged physics file")
    with np.load(WORK/"validation_physics.npz", allow_pickle=False) as f:
        reference = f["base"]
    job = dict(steps=cfg.steps, checkpoint_sha256=hashes, policies=names, parents=cfg.parents,
               source={p.name: file_sha(p) for p in
                       (Path(__file__), HERE/"export_fork.py", Path(sys.modules["fork.model"].__file__),
                        Path(sys.modules["p11_family"].__file__), Path(sys.modules["p11_physics"].__file__),
                        Path(sys.modules["p11_family"].__file__).with_name("p11_step.cpp"))},
               data_sha=file_sha(WORK/"validation.npz"), physics_sha=metadata["output"],
               numpy=np.__version__, torch=torch.__version__, hardware=False)
    out = cfg.out
    out.mkdir(exist_ok=True, parents=True)
    info = dict(config=digest(encode(job)), status="running")
    with heartbeat(out, info):
        manifest = out / "config.json"
        if manifest.exists() and digest(manifest.read_bytes()) != info["config"]:
            raise ValueError("changed experiment, use a fresh directory")
        atomic(manifest, encode(job))
        parts = []
        for offset in range(0, cfg.parents*8, 32):
            path = out / f"part_{offset:04d}.npz"
            marker = path.with_suffix(".done")
            if marker.exists():
                if not cfg.resume or json.loads(marker.read_bytes()) != dict(input=info["config"],
                        offset=offset, output=file_sha(path), exit=0):
                    raise ValueError("incompatible completion record")
            else:
                batch = {k: v[offset:offset+32] for k, v in raw.items()}
                data = execute(offset, batch, models, names, reference)
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez(f, **data)
                path.with_suffix(".partial").replace(path)
                atomic(marker, encode(dict(input=info["config"], offset=offset,
                                           output=file_sha(path), exit=0)))
            parts.append(file_sha(path))
            info["last_checkpoint"] = path.name
            print("histories", offset+32, "of", cfg.parents*8, flush=True)
        atomic(out / "prediction.lock.json", encode(dict(info, parts=parts, exit=0, status="frozen")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, default=WORK.parent/"train")
    cli.add_argument("--steps", type=int, choices=(500, 2500, 20000), default=2500)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--parents", type=int, default=128)
    cli.add_argument("--resume", action="store_true")
    run(cli.parse_args())
