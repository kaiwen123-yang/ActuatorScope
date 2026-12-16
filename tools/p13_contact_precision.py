"""AS-P13HP. Fixed independent free-motion panel, with clock and noise diagnostics.

Same 2048 development parents across all sensitivity checks. No hardware or live I/O.
"""
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import p13_contact as core
from p13_contact import (BLOCK, ROOT, LOCK, check, np, plant, infer, locked,
                         legacy_predict, record, now, digest)

SEED = 13121632
SIZE = 2048
WORK = ROOT/"local/p13/contact_precision_v2"
OLD = ROOT/"local/p13/contact_precision"
OLD_CODE = "bd170b1c58d01e23f1e3b256271931711b6dffd42ac3a2458e2d9ce6d4cf9633"
STAGES = ("shared", "noise", "clock_noise")
CAUSES = ("not_effective", "same_ramp", "same_raw", "saturation", "other_equal_effort",
          "reconverged", "measurement_alias")


def signature():
    lock = json.loads(LOCK.read_text())
    scorer = plant.digest(Path(__file__).with_name("p13_contact_score.py"))
    check(core.signature() == lock["code"] and scorer == lock["scorer"], "changed primary study")
    return digest((core.signature(), plant.digest(LOCK), plant.digest(Path(__file__)), scorer))


def independent_design(pid, seed=SEED):
    """Explicitly extend the new root to 2048. Verify sampling against the prior generator."""
    check(0 <= pid < SIZE and seed in (SEED, core.SEED), "new development range")
    rng = np.random.default_rng([seed, pid])
    task = 1+pid % 4
    direction = rng.choice([-1., 1.])
    amplitude = direction*rng.uniform(.032, .105)
    turn = rng.uniform(68, 130)
    q0 = rng.uniform(-.025, .025)
    t = np.arange(201)
    if task == 1:
        ref = q0+amplitude*.5*(1-np.cos(np.pi*np.minimum(1., t/turn)))
    elif task == 4:
        ref = q0+amplitude*np.sin(2*np.pi*t/200)
    else:
        phase = np.where(t < turn, t/turn, 1+(t-turn)/(200-turn))
        ref = q0+amplitude*.5*(1-np.cos(np.pi*phase))
    u = np.full((2, 240), q0)
    u[:, 24:92] += direction*rng.uniform(.015, .12)*np.sin(np.linspace(0, 2*np.pi, 68))
    if task == 4:
        u[:, 40:] = ref[:-1]
    if task == 3:
        span = int(rng.choice([0, 18, 31, 53]))
        u[:, 154-span:154] -= direction*rng.uniform(.08, .30)
    centre = q0 + direction*(1-2*((pid//4) % 2))*rng.uniform(.28, .36)
    excursion = rng.choice([-1., 1.])*rng.uniform(.12, .16)
    u[:, 154:] = centre
    u[:, 200:214] += np.array([[excursion], [-excursion]])
    u[:, 214:228] -= np.array([[excursion], [-excursion]])
    np.testing.assert_array_equal(np.sort(u[0]), np.sort(u[1]))
    np.testing.assert_allclose(np.ptp(np.abs(np.diff(u, axis=1)).sum(1)), 0., rtol=0., atol=1e-12)
    np.testing.assert_allclose(np.ptp((u*u).sum(1)), 0., rtol=0., atol=1e-12)
    params = np.tile(plant.P0, (4, 1))
    params[:, :4] *= rng.uniform(.6, 1.4, (4, 4))
    params[:, 4] *= rng.uniform(.55, 1.45)
    params[:, 5] = rng.uniform(110, 320, 4)
    params[:, 6] *= rng.uniform(0, 3, 4)
    params[:, 7] = rng.permutation([1, 2, 3, 4])
    params[:, 8] = [0, 1, 2, 1]
    params[:, 9] = [0, rng.choice([0, 1]), rng.choice([0, 2, 3]), rng.choice([2, 3])]
    params[:, 10] = rng.choice([1., .45, .22], 4)
    params[:, 11] = rng.choice([5., 12., 1e4], 4)
    params[:, 12] = rng.choice([1250., 5000., 1e8], 4)
    params[:, 13] = rng.uniform(-.3, .3, 4)
    params[:, 14] = rng.uniform(0., .06, 4)
    params[:, 15] = rng.uniform(.6, 1.4, 4)
    unit = rng.choice([.0001, .0005], 4).repeat(2)
    clock = rng.integers(0, 2, 4).repeat(2)
    return np.tile(u, (4, 1)), params.repeat(2, 0), ref, unit, clock, rng.uniform(.027, .073), rng.permutation(3)


def reception(trace, reference, pid, independent_noise, independent_clock):
    """Only change source events from tick 200. Keep T4's committed goal and previous cycle."""
    rng = np.random.default_rng([SEED, pid, 9])
    alternate = np.random.default_rng([SEED, pid, 71])
    delay = np.repeat(rng.integers(1, 4, size=(4, 240)), 2, axis=0)
    eps = np.repeat(rng.normal(0, .15, (4, 240, 2)), 2, axis=0)
    other_delay = alternate.integers(1, 4, size=(4, 240))
    other_eps = alternate.normal(0, .15, (4, 240, 2))
    if independent_noise:
        eps[1::2, 200:] = other_eps[:, 200:]
    if independent_clock:
        delay[1::2, 200:] = other_delay[:, 200:]
    t = np.arange(240)
    source = np.maximum.accumulate(t-delay, axis=1).clip(min=0)
    repeated = np.diff(source, axis=1, prepend=-1) == 0
    result = reference.copy()
    quantum = result[:, :, 6:7]*np.array([1., 100.])
    raw = np.rint(trace[:, :, :2]/quantum+eps)*quantum
    measured = raw[np.arange(8)[:, None], source]
    result[:, 3:, 1] = measured[:, 3:, 0]
    result[:, 3:, 5] = measured[:, 3:, 1]
    result[:, 3:, 4] = repeated[:, 3:]
    result[:, :, 2] = np.diff(result[:, :, 1], axis=-1, prepend=result[:, :1, 1])*1000
    result[:, :, 3] = .001*np.where(result[:, :, 7] == 1, t-source, 2.)
    np.testing.assert_array_equal(result[:, :200], reference[:, :200])
    np.testing.assert_array_equal(result[::2], reference[::2])
    if not independent_noise:
        np.testing.assert_array_equal(result, reference)
    check(np.all((t-source)[:, 3:] >= 1) and np.all((t-source)[:, 3:] <= 3), "age")
    return result, source


def matching(rx, source):
    """Raw observation slots and receiver-side freshness tests, with unchanged thresholds."""
    fresh = rx[:, :, 4] == 0
    t = np.arange(240)
    check(np.all(fresh[:, -10:].any(1)), "no valid sample")
    support = np.where(fresh, t, -1)
    last = np.sort(support, axis=1)[:, -10:]
    check(last.min() >= 0, "short tape")
    newest = rx[np.arange(len(rx))[:, None], last]
    same_arrival = np.all(last[::2] == last[1::2], axis=1)
    last_source = source[np.arange(len(rx))[:, None], last]
    check(np.all(np.diff(last_source, axis=1) > 0), "counted repeated packet")
    aligned = same_arrival & (last_source[::2] == last_source[1::2]).all(1)
    slot = rx[:, -10:]
    eq_fresh = (fresh[::2, -10:] == fresh[1::2, -10:]).all(1)
    out = dict(fresh_count=fresh[::2, -10:].sum(1), first_unique=last[::2, 0],
               last_source=source[::2, -1], source_aligned=aligned)
    for tag in ("strict", "tolerance"):
        tol = np.zeros((len(rx)//2, 1, 8))
        if tag == "tolerance":
            tol[:, 0, [1, 2, 5]] = rx[::2, -1, 6, None]*[2., 4000., 200.]
            tol += 1e-12
        valid = (abs(slot[::2]-slot[1::2]) <= tol).all(2)
        clean = abs(newest[::2, :, 1:]-newest[1::2, :, 1:]) <= tol[:, :, 1:]
        # Last-ten-new-feedback keeps the official sent-command window fixed.
        # Extending sent commands as well can expose the earlier plateau order.
        out[tag+"_slots"] = valid.all(1)
        out[tag+"_fresh"] = eq_fresh & (valid | ~fresh[::2, -10:]).all(1)
        out[tag+"_ten_feedback"] = aligned & clean.all((1, 2))
        out[tag+"_ten_complete"] = out[tag+"_ten_feedback"] & (last[::2, 0] >= 228)
    return out


def reference_tape(tape, params, cut):
    """Reconstruct unlogged target position. Trace column 6 is the integrator."""
    f = tape[:, 0, 0].copy()
    p, v = f.copy(), np.zeros_like(f)
    alpha, speed, accel = params[:, 10:13].T
    pos, velocity = np.empty(tape.shape[:2]), np.empty(tape.shape[:2])
    for k, command in enumerate(tape[:, :, 7].T):
        f += alpha*(command-f)
        desired = np.clip((f-p)*1000, -speed, speed)
        v += np.clip(desired-v, -.001*accel, .001*accel)
        p += .001*v
        pos[:, k] = p
        velocity[:, k] = v
    for col, x in ((6, p), (7, v), (10, f)):
        np.testing.assert_array_equal(cut[:, col], x)
    e = pos-tape[:, :, 0]
    kp, kd = params[:, 0:1], params[:, 1:2]
    inner = np.clip(kp/kd*e, -7., 7.)-tape[:, :, 5]
    raw = np.where(params[:, 8:9] == 2, kd*inner, kp*e-kd*tape[:, :, 5])
    raw += np.where(params[:, 8:9] == 0, 0., tape[:, :, 6])
    np.testing.assert_allclose(raw, tape[:, :, 3], rtol=0, atol=1e-11)
    return pos, velocity, np.diff(velocity, axis=1, prepend=0.)*1000


def causes(tape, source, params, cut):
    """Classify what has reached each sensor before the latest sampled instant."""
    tau = np.clip(tape[:, :, 3], -tape[:, :, 4], tape[:, :, 4])
    first = (tape[::2, :, 7] != tape[1::2, :, 7]).argmax(1)
    np.testing.assert_array_equal(first, 200+params[::2, 7].astype(int))
    stop = source[::2, -1]
    active = (np.arange(240) >= first[:, None]) & (np.arange(240) < stop[:, None])
    same_torque = ~((tau[::2] != tau[1::2]) & active).any(1)
    raw = tape[:, :, 3]
    same_raw = ~((raw[::2] != raw[1::2]) & active).any(1)
    over = np.abs(raw) > tape[:, :, 4]
    plateau = (over[::2] & over[1::2] & (tau[::2] == tau[1::2]) &
               (raw[::2] != raw[1::2]) & active).any(1)
    pos, vel, accel = reference_tape(tape, params, cut)
    same_pos = ~((pos[::2] != pos[1::2]) & active).any(1)
    ramp = np.isclose(abs(vel), params[:, 11:12]) | np.isclose(abs(accel), params[:, 12:13])
    moving = (ramp[::2] & ramp[1::2] & active).any(1)
    raw_measured = tape[np.arange(len(tape))[:, None], source[:, -10:], :2]
    same_measured = np.all(raw_measured[::2] == raw_measured[1::2], axis=(1, 2))
    return np.select([stop <= first, same_raw & same_pos & moving, same_raw, same_torque & plateau,
                      same_torque, same_measured], np.arange(6), default=6)


def execute(begin, code, legacy):
    path = WORK/f"block_{begin:04}.npz"
    marker = path.with_suffix(".done")
    cfg = dict(root=SEED, start=begin, count=BLOCK, code=code)
    if marker.exists():
        info = json.loads(marker.read_text())
        check(info["config"] == cfg and info["exit"] == 0 and info["sha256"] == plant.digest(path),
              "old precision output")
        return info
    check(not path.exists(), "unverified data block")
    ids = np.arange(begin, begin+BLOCK)
    with patch.object(core, "SEED", SEED), patch.object(core, "design", independent_design):
        d = core.data(ids, None, True)
    u = d["rx"][:, :, 0]
    _, end, hist = plant.simulate(plant.start(u), d["params"], u[:, None], trace=True)
    np.testing.assert_array_equal(end[:, 0], d["cut"])
    tape = hist[:, 0]
    plan, gain = d["plan"], d["gain"]
    raw = {k: hashlib.sha256(d[k].tobytes()).hexdigest() for k in ("rx", "plan", "labels", "params")}
    # The first run used an incorrect diagnostic column. Keep only verified
    # fitted outputs and recompute all clock and cause fields.
    old_file = OLD/path.name
    reuse = old_file.exists()
    if reuse:
        receipt = json.loads(old_file.with_suffix(".done").read_text())
        check(receipt["exit"] == 0 and receipt["raw"] == raw and receipt["config"] == dict(cfg, code=OLD_CODE)
              and receipt["sha256"] == plant.digest(old_file), "legacy raw inputs or predictions changed")
        with np.load(old_file, allow_pickle=False) as old:
            values = {k: old[k] for k in old.files if k != "cause" and not k.startswith(
                     ("shared_", "clock_noise_", "noise_"))}
            values.update(noise_G0=old["noise_G0"], noise_G1=old["noise_G1"])
        np.testing.assert_array_equal(values["J"], plant.rms(d["labels"]-d["ref"][:, None]).reshape(-1, 2, 7))
    extra = {}
    for k, stage in enumerate(STAGES):
        rx, source = map(np.concatenate, zip(*(reception(tape[i*8:i*8+8], d["rx"][i*8:i*8+8],
                                                 int(pid), k >= 1, k == 2) for i, pid in enumerate(ids))))
        match = matching(rx, source)
        if k == 0 and not reuse:
            window = rx[:, -120:, :6]
            d["G0"] = infer(window, plan, gain, None)[0]
            d["G1"] = np.asarray(legacy(*(a.astype("f") for a in (window, plan, gain))))
            pred = core.bank_predict(rx[:, :, :6], plan, gain, d["ref"], None)
            values = core.pack(d, pred)
        if k == 0:
            np.testing.assert_array_equal(match["strict_slots"], values["exact"])
            np.testing.assert_array_equal(match["tolerance_slots"], values["approx"])
            extra["cause"] = causes(tape, source, d["params"], end[:, 0])
        if k == 1 and not reuse:
            # Only B's post-intervention readout changed; other trajectories and observations remain intact.
            win = rx[1::2, -120:, :6]
            args = win, plan[1::2], gain[1::2]
            new0 = infer(*args, None)[0]
            new1 = np.asarray(legacy(*(a.astype("f") for a in args)))
            for name, pred_b in (("G0", new0), ("G1", new1)):
                check(np.isfinite(pred_b).all(), "noise prediction")
                a = values[name+"_action"].copy()
                a[:, 1] = plant.rms(pred_b-d["ref"][1::2, None]).argmin(1)
                actual = np.take_along_axis(values["J"], a[..., None], axis=2)[..., 0]
                extra[stage+"_"+name] = (actual-values["J"].min(2)).mean(1)
        extra.update({stage+"_"+key: val for key, val in match.items()})
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **values, **extra)
    tmp.replace(path)
    result = dict(config=cfg, sha256=plant.digest(path), raw=raw, hardware=False, exit=0,
                  reused_model_scores=receipt["sha256"] if reuse else None)
    record(marker, result)
    return result


def main():
    with locked(WORK):
        check(core.jax.devices()[0].platform == "cpu", "CPU only")
        # Confirm the sampling implementation itself matches the locked version at its own root.
        for pid in range(1024):
            for original, alias in zip(core.design(pid), independent_design(pid, core.SEED)):
                np.testing.assert_array_equal(original, alias)
        code = signature()
        plant.WORK = WORK/"kernels"
        legacy = legacy_predict()
        jobs = []
        for begin in range(0, SIZE, BLOCK):
            started = time.monotonic()
            record(WORK/"heartbeat.json", dict(begin=begin, total=SIZE, updated=now(), signature=code,
                   hardware=False, root=SEED))
            try:
                jobs.append(execute(begin, code, legacy))
            except Exception as exc:
                record(WORK/f"failed_{time.time_ns()}.json", dict(time=now(), error=repr(exc), begin=begin))
                raise
            print(begin+BLOCK, "/", SIZE, round(time.monotonic()-started, 3), "s", flush=True)
        record(WORK/"precision.done", dict(code=code, jobs=jobs, lock=plant.digest(LOCK), exit=0))


if __name__ == "__main__":
    main()
