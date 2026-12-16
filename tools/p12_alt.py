"""AS-P12H. Synthetic load clamp and release under identical amplitude interventions.

Run at the repository root, Linux / g++ / JAX CPU. See p12_alt.md for scope.
Uses only the generator for development parents 0..511. No hardware API.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["AS_THREADS"] = str(min(4, max(1, int(os.getenv("AS_THREADS", "4")))))
import numpy as np
import jax
from p11_dag import locked, now, record
import p11_family as plant
import p11_physics as phys
import p11_wide

ROOT = plant.ROOT
WORK = ROOT/"local/p12/alternate"
CASES = {"opposing_held": (-1, True), "opposing_free": (-1, False),
         "aligned_held": (1, True), "aligned_free": (1, False)}
STEP_SHA = "d70b5a4c7c1bc8ca4537f7f61a1ed4b08627b10355207b4dcaff4c4ee1d70937"
BLOCK = 32


def check(test, message):
    if not test:
        raise ValueError(message)


def code_hash():
    files = [Path(__file__), plant.SRC]
    files += [Path(__file__).with_name(name+".py") for name in
              ("p11_family", "p11_wide", "mm_physics", "joint_dynamics", "p11_physics", "p11_dag")]
    versions = [sys.version, np.__version__, jax.__version__,
                subprocess.check_output(["g++", "-dumpfullversion"]).decode().strip()]
    return hashlib.sha256(json.dumps([versions, [plant.digest(f) for f in files]]).encode()).hexdigest()


def compile_history():
    """Use the pinned repository plant. Only the load acceleration equation changes.

    A bilateral external reaction cancels shaft torque at zero load speed.
    Rotor, wind-up, friction, thermal, delay, filter and shaft dynamics are unaltered.
    Neither this derivative nor the source file is used for free-space predictions.
    """
    source = plant.SRC.read_text(encoding="utf-8")
    check(hashlib.sha256(source.encode()).hexdigest() == STEP_SHA, "unreviewed source revision")
    old = "w+=dt*shaft/p[4];"
    check(source.count(old) == 1, "load derivative")
    # Constrained initial w is zero and its derivative vanishes. No projection at release.
    text = source.replace(old, "w += dt*(shaft-shaft)/p[4];")
    binary = WORK/("held_"+hashlib.sha256(text.encode()).hexdigest()[:16]+".so")
    if not binary.exists():
        tmp = binary.with_suffix(".pending")
        subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-fopenmp", "-shared",
                        "-ffp-contract=off", "-x", "c++", "-", "-o", str(tmp)],
                       input=text.encode(), check=True)
        tmp.replace(binary)
    run = ct.CDLL(str(binary)).rollout
    run.argtypes = [ct.c_int]*4+[ct.c_void_p]*7
    run.restype = None
    return run


def history(state, params, u, hold):
    if hold is None:
        _, end, trace = plant.simulate(state, params, u[:, None], trace=True)
        return end[:, 0], trace[:, 0]
    n, h = u.shape
    check(state.shape == (n, 19) and params.shape == (n, 16)
          and np.all(state[:, 3] == 0), "invalid locked initial velocity or shape")
    check(np.all((params[:, 7] >= 1) & (params[:, 7] <= 4)) and
          not ((params[:, 8] == 2) & (params[:, 9] == 1)).any(), "invalid delay or reserved law")
    arrays = [np.ascontiguousarray(v, np.float64) for v in (state, params, u, np.zeros(n))]
    trace, end, load = np.empty((n, h, 9)), np.empty((n, 19)), np.empty((n, h))
    hold(n, h, 1, int(os.environ["AS_THREADS"]),
         *(v.ctypes.data for v in arrays+[trace, end, load]))
    check(np.isfinite(end).all() and np.all(load == state[:, 2, None])
          and np.all(end[:, 3] == 0), "constraint or numerical failure")
    return end, trace


def design(ids, sign):
    check(len(ids) == BLOCK and np.all((0 <= ids) & (ids < 512)), "development only")
    params, reference, quant, known, scale, rotation = map(
        np.stack, zip(*(plant.design(int(i))[1:] for i in ids)))
    q0 = reference[:, 0]
    # Only the signed excitation is reversed. Both pressure levels share drive and timing.
    direction = np.sign(reference[:, 50]-q0)*sign
    hist = np.broadcast_to(q0[:, None, None], (len(ids), 8, 240)).copy()
    cycle = ids % 4 == 3
    hist[cycle, :, 40:] = reference[cycle, None, :-1]
    hist[:, :, 180:224] = q0[:, None, None]+direction[:, None, None]*np.tile([.32, .72], 4)[None, :, None]
    hist[:, :, 224:] = q0[:, None, None]+direction[:, None, None]*.36
    params = params.reshape(-1, 16)
    params[:, 10:13] = [1., 1e4, 1e8]
    return hist.reshape(-1, 240), params, reference, quant, known, scale, rotation


def make_cases(ids, sign, hold):
    u, params, ref, quant, known, scale, rotation = design(ids, sign)
    start = plant.start(u)
    cut, tr = history(start, params, u, hold)
    # No manual change to any state when the external constraint is removed.
    np.testing.assert_array_equal(cut[:, 11:15], u[:, -4:][:, ::-1])
    rngs = [np.random.default_rng([111216, int(i), 1]) for i in ids]
    rx, plan, gain = [], [], []
    for k, i in enumerate(ids):
        sl = slice(k*8, k*8+8)
        obs = plant.receive(tr[sl], u[sl], quant[k], known[k], rngs[k])
        m, g = plant.menus(ref[k], 1+i % 4, obs, scale[k], rotation[k])
        rx.append(obs)
        plan.append(m)
        gain.append(g)
    rx, plan, gain = map(np.concatenate, (rx, plan, gain))
    check(np.array_equal(plan[::2], plan[1::2]) and np.array_equal(gain[::2], gain[1::2]),
          "inconsistent A/B plans")
    # The T4 correction is zero outside its envelope. The last sample used is at index 176.
    y, _, _ = plant.simulate(cut, params, plan, gain)
    rerun = plant.simulate(cut, params, plan[:, ::-1], gain[:, ::-1])[0]
    np.testing.assert_array_equal(y, rerun[:, ::-1])
    changed = (plan != plan[:, :1]) | (gain != gain[:, :1])[:, :, None]
    first = np.where(changed.any(-1), changed.argmax(-1), 200)
    keep = np.arange(200) < (first+params[:, 7, None])[:, :, None]
    check(np.all((y == y[:, :1]) | ~keep), "branch prefix")
    if hold is None:
        full = np.concatenate([u, plan[:, 0]], axis=1)
        np.testing.assert_array_equal(y[:, 0], plant.simulate(start, params, full[:, None])[0][:, 0, 240:])
    goal = np.repeat(ref[:, 1:], 8, axis=0)
    aa = []
    for k, g in enumerate(rngs):
        sl = slice(k*8, k*8+8)
        original = y[sl, 0]
        dt = g.uniform(-.35, .35, (2, 8, 1))
        noise = dt*np.gradient(original, axis=1)+g.normal(0., .00008, (2, 8, 200))
        unit = quant[k, :, None]
        aa.append(np.diff(plant.rms(np.rint((original+noise)/unit)*unit-goal[sl]), axis=0)[0])
    return dict(parent=np.repeat(ids, 8), rx=rx, plan=plan, gain=gain, params=params, cut=cut,
                aa=np.concatenate(aa), ref=goal, labels=y, clip=np.abs(tr[:, :, 3]) > tr[:, :, 4])


def estimate(rx, plans, gains, hold):
    """G0. Infer states and unknown firmware from the identical last 120 ms input as G1."""
    u = rx[:, :, 0]
    n, h = u.shape
    check(h == 120 and rx.shape[2] == 6, "observable window")
    state = plant.start(u)
    # First measured angle, finite difference and current, with a static twist approximation.
    state[:, 0] = rx[:, 0, 1]
    state[:, 1] = rx[:, 0, 2].clip(-15., 15.)
    state[:, 2] = state[:, 0]-.5994*rx[:, 0, 5]/160
    state[:, 4] = rx[:, 0, 5]
    stamp = np.arange(h)-np.rint(1000*rx[:, :, 3]).astype(int)
    valid = (stamp >= 0) & (rx[:, :, 4] == 0)
    observed = rx[:, :, [1, 5]]

    def evaluate(p):
        end, trace = history(state, p, u, hold)
        prediction = trace[np.arange(n)[:, None], stamp.clip(0), :2]
        residual = np.where(valid[..., None], (prediction-observed)/[.0006, .08], 0.)
        return phys.norm(residual), end

    bank = phys.catalog("known")
    bank[:, 10:13] = [1., 1e4, 1e8]
    scores = np.stack([evaluate(np.tile(p, (n, 1)))[0] for p in bank])
    p = bank[scores.argmin(0)].copy()
    score = scores.min(0)
    for delta in (.22, .09):
        for col, lo, hi in [(0, 16.8, 39.2), (4, .0033, .0087), (3, 1.701, 3.969),
                            (1, .39, .91), (5, 110., 320.), (15, .6, 1.4)]:
            init = p[:, col].copy()
            best = init.copy()
            for direction in (-1, 1):
                p[:, col] = np.clip(init+direction*delta*plant.P0[col], lo, hi)
                error, _ = evaluate(p)
                accept = error < score
                best[accept] = p[accept, col]
                score = np.minimum(error, score)
            p[:, col] = best
    _, inferred = evaluate(p)
    return plant.simulate(inferred, p, plans, gains)[0]


def prepare(name, end, run, signature, legacy):
    sign, clamped = CASES[name]
    hold = run if clamped else None
    items = []
    for begin in range(0, end, BLOCK):
        file = WORK/name/f"block_{begin:03}.npz"
        file.parent.mkdir(exist_ok=True)
        done = file.with_suffix(".done")
        config = dict(signature=signature, case=name, begin=begin, parents=BLOCK)
        if file.exists() and done.is_file():
            info = json.loads(done.read_text())
            check(info == dict(config, exit=0, sha256=plant.digest(file)), "old or altered cache")
            items.append(info)
            continue
        check(not file.exists(), "orphan result, inspect before continuing")
        t0 = time.monotonic()
        d = make_cases(np.arange(begin, begin+BLOCK), sign, hold)
        view = d["rx"][:, -120:, :6]
        args = view, d["plan"], d["gain"]
        d["G0"] = estimate(*args, hold).astype("f")
        d["G1"] = np.asarray(legacy(*(a.astype("f") for a in args)))
        check(d["G0"].shape == d["G1"].shape == d["labels"].shape == (8*BLOCK, 7, 200),
              "prediction shape")
        check(all(np.isfinite(x).all() for x in d.values()), "non-finite output")
        tmp = file.with_suffix(".pending.npz")
        np.savez(tmp, **d)
        tmp.replace(file)
        info = dict(config, exit=0, sha256=plant.digest(file))
        record(done, info)
        items.append(info)
        record(WORK/"heartbeat.json", dict(updated=now(), case=name, finished=begin+BLOCK,
                                           total=end, signature=signature, hardware=False))
        print(name, begin+BLOCK, "/", end, round(time.monotonic()-t0, 3), "s", flush=True)
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    end = BLOCK if a.pilot else 512
    check(jax.devices()[0].platform == "cpu", "CPU only")
    jax.config.update("jax_default_matmul_precision", "highest")
    # Exact P11D narrow G1, without the unnecessary large-head evaluations.
    legacy = jax.jit(jax.vmap(lambda x, u, g: p11_wide.one(x, u, g)[0][0]))
    signature = code_hash()
    plant.WORK = WORK/"free_kernel"
    with locked(WORK):
        run = compile_history()
        reports = {case: prepare(case, end, run, signature, legacy) for case in CASES}
        record(WORK/f"completed_{end}.json", dict(exit=0, signature=signature, cases=reports,
                                                  histories=8*end*len(CASES), hardware=False))


if __name__ == "__main__":
    main()
