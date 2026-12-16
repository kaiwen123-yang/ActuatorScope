"""AS-P13HM. Fixed seven-gain menu and independent source-time diagnostics.

Run dev before replay. This is a free-motion simulator, never a device controller.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import p13_contact as h
import p13_contact_precision as hp
from p13_contact import (ROOT, BLOCK, check, np, plant, legacy_predict, menu, infer,
                         record, now, digest, locked)

CASES = {"dev": (13121631, 512), "repeat": (13121652, 4096)}
MENU = (0., -.40, -.20, .15, .35, .60, .95)
WORK = ROOT/"local/p13/menu"
FREEZE = ROOT/"results/p13_contact_menu_lock.json"


def signature():
    return digest((hp.signature(), plant.digest(Path(__file__)), CASES, MENU))


def align(obs, source):
    """Oracle timing diagnostic only. No interpolation and no access to future packets."""
    histories = []
    for k in range(0, len(obs), 2):
        # Each pair of indices identifies two actually received observations of
        # the very same physical source instant, even when receipt clocks differ.
        stamp, a, b = np.intersect1d(source[k], source[k+1], return_indices=True)
        check(len(stamp) >= 11, "too few common source events")
        last, a, b = stamp[-11:], a[-11:], b[-11:]
        check(not obs[k, a, 4].any() and not obs[k+1, b, 4].any(), "nonfresh source event")
        q = obs[k, a, 1]-obs[k+1, b, 1]
        current = obs[k, a, 5]-obs[k+1, b, 5]
        velocity = np.diff(q)*1000/np.diff(last)
        unit = obs[k, -1, 6]
        strict = not np.any(q) and not np.any(current[1:])
        near = (np.max(abs(q[1:])) <= 2*unit+1e-12 and np.max(abs(current[1:])) <= 200*unit+1e-12
                and np.max(abs(velocity)) <= 4000*unit+1e-12)
        # Include every sent command back to the earliest retained source time
        # in a separate diagnostic. The primary ten-slot rule is unchanged.
        last_commands = np.array_equal(obs[k, last[1]:, 0], obs[k+1, last[1]:, 0])
        histories.append((strict, near, strict and last_commands, near and last_commands,
                          last[1], last[-1], np.count_nonzero(stamp >= 228)))
    return dict(zip(("strict_source", "tolerance_source", "strict_extended", "tolerance_extended",
                     "earliest_source", "latest_source", "common_since_228"), np.array(histories).T))


def old_block(begin):
    original = h.WORK/"dev.done"
    lock = json.loads(h.LOCK.read_text())
    check(plant.digest(original) == lock["dev"], "original development manifest")
    jobs = json.loads(original.read_text())["jobs"]
    path = h.WORK/"free_native"/f"block_{begin:04}.npz"
    info = json.loads(path.with_suffix(".done").read_text())
    check(info in jobs and info["exit"] == 0 and info["sha256"] == plant.digest(path), "old block")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}, info


def raw(ids, root):
    if root == h.SEED:
        rows = [h.design(int(pid)) for pid in ids]
    else:
        with patch.object(hp, "SEED", root), patch.object(hp, "SIZE", CASES["repeat"][1]):
            rows = [hp.independent_design(int(pid), root) for pid in ids]
    u, params, ref, unit, clock, width, perm = map(np.stack, zip(*rows))
    u, params = u.reshape(-1, 240), params.reshape(-1, 16)
    init = plant.start(u)
    _, state, trace = plant.simulate(init, params, u[:, None], trace=True)
    cut, hist = state[:, 0], trace[:, 0]
    records, plans, gains, streams = [], [], [], []
    for k, pid in enumerate(ids):
        sl = slice(k*8, k*8+8)
        rng = np.random.default_rng([root, int(pid), 9])
        rx = plant.receive(hist[sl], u[sl], unit[k], clock[k], rng)
        cmd, gain = menu(1+pid % 4, ref[k], width[k], perm[k], rx)
        if pid % 4 == 0:
            gain[:] = MENU
        records.append(rx)
        plans.append(cmd)
        gains.append(gain)
        streams.append(rng)
    rx, plan, gain = map(np.concatenate, (records, plans, gains))
    np.testing.assert_array_equal(rx[::2, :200], rx[1::2, :200])
    np.testing.assert_array_equal(plan[::2], plan[1::2])
    np.testing.assert_array_equal(gain[::2], gain[1::2])
    np.testing.assert_array_equal(u[::2, -12:], u[1::2, -12:])
    return dict(rx=rx, plan=plan, gain=gain, ref=ref[:, 1:].repeat(8, 0), params=params,
                cut=cut, hist=hist, streams=streams, unit=unit)


def predict(hx, plan, gains, goal, legacy):
    args = hx[:, -120:, :6], plan, gains
    g0 = infer(*args, None)[0]
    g1 = np.asarray(legacy(*(x.astype("f") for x in args)))
    check(np.isfinite(g0).all() and np.isfinite(g1).all(), "estimator output")
    return {name: plant.rms(y-goal[:, None]).argmin(1) for name, y in (("G0", g0), ("G1", g1))}


def process(begin, fold, root, legacy, code):
    file = WORK/fold/f"block_{begin:04}.npz"
    file.parent.mkdir(parents=True, exist_ok=True)
    marker = file.with_suffix(".done")
    cfg = dict(begin=begin, count=BLOCK, root=root, code=code)
    if marker.exists():
        info = json.loads(marker.read_text())
        check(info["config"] == cfg and info["exit"] == 0 and info["sha256"] == plant.digest(file),
              "changed menu block")
        return info
    check(not file.exists(), "orphan output")
    ids = np.arange(begin, begin+BLOCK)
    d = raw(ids, root)
    rx, plan, gain, goal = (d[name] for name in ("rx", "plan", "gain", "ref"))
    n = len(rx)
    current = np.ones(BLOCK, dtype=bool)
    assignments = {k: np.empty(n, dtype=int) for k in ("G0", "G1")}
    info = {key: hashlib.sha256(d[key].tobytes()).hexdigest() for key in ("rx", "plan", "ref", "params")}
    if fold == "dev":
        old, tag = old_block(begin)
        check(all(info[k] == tag["raw"][k] for k in info), "old sampling or menu changed")
        current = ids % 4 == 0
        J = old["J"].reshape(n, 7).copy()
        half = old["half"].copy()
        aa = old["aa"].ravel().copy()
        for method in assignments:
            assignments[method][:] = old[method+"_action"].ravel()
        info["reused"] = tag["sha256"]
    else:
        J, half, aa = np.empty((n, 7)), np.empty(n//2), np.empty(n)
    take = current.repeat(8)
    p = d["params"][take]
    cmd, g = plan[take], gain[take]
    y = plant.simulate(d["cut"][take], p, cmd, g)[0]
    check(np.isfinite(y).all(), "invalid plant output")
    np.testing.assert_array_equal(y, plant.simulate(d["cut"][take], p, cmd[:, ::-1], g[:, ::-1])[0][:, ::-1])
    changed = (cmd != cmd[:, :1]) | (g != g[:, :1])[:, :, None]
    first = np.where(changed.any(-1), changed.argmax(-1), 200)
    prefix = np.arange(200) < (first+p[:, 7, None])[:, :, None]
    check(np.all((y == y[:, :1]) | ~prefix), "menu before effective instant")
    score = plant.rms(y-goal[take, None])
    if fold == "dev":
        np.testing.assert_array_equal(J[take, 0], score[:, 0])
    J[take] = score
    change = y[:, 1:]-y[:, :1]
    half[current.repeat(4)] = .5*plant.rms(change[::2]-change[1::2]).mean(-1)
    for idx, k in enumerate(np.flatnonzero(current)):
        rng = d["streams"][k]
        anchor = y[8*idx:8*idx+8, 0]
        noisy = anchor + rng.uniform(-.35, .35, (2, 8, 1))*np.gradient(anchor, axis=1)
        noisy += rng.normal(0., .00008, (2, 8, 200))
        step = d["unit"][k, :, None]
        sl = slice(k*8, k*8+8)
        ab = np.diff(plant.rms(np.rint(noisy/step)*step-goal[sl]), axis=0)[0]
        if fold == "dev":
            np.testing.assert_array_equal(aa[sl], ab)
        aa[sl] = ab
    choices = predict(rx[take], cmd, g, goal[take], legacy)
    for method, chosen in choices.items():
        assignments[method][take] = chosen
    J = J.reshape(-1, 2, 7)
    out = dict(pid=ids.repeat(4), J=J, aa=aa.reshape(-1, 2), half=half,
               forced=J.mean(1).min(-1)-J.min(-1).mean(1),
               law=np.array(["PD", "PID", "cascade"])[d["params"][::2, 8].astype(int)])
    for j, stage in enumerate(hp.STAGES):
        with patch.object(hp, "SEED", root):
            obs, sources = map(np.concatenate, zip(*(hp.reception(d["hist"][8*i:8*i+8],
                   rx[8*i:8*i+8], int(pid), j >= 1, j == 2) for i, pid in enumerate(ids))))
        matches = hp.matching(obs, sources)
        out[stage+"_strict"] = matches["strict_slots"]
        out[stage+"_tolerance"] = matches["tolerance_slots"]
        if j == 2:
            out.update(align(obs, sources))
            continue
        selected = {key: values.copy() for key, values in assignments.items()}
        if j == 1:
            noisy_choices = predict(obs[1::2], plan[1::2], gain[1::2], goal[1::2], legacy)
            for method in selected:
                selected[method][1::2] = noisy_choices[method]
        for method, actions in selected.items():
            chosen = np.take_along_axis(J, actions.reshape(-1, 2, 1), axis=2)[..., 0]
            out[stage+"_"+method] = (chosen-J.min(-1)).mean(1)
            out[stage+"_"+method+"_pick"] = actions.reshape(-1, 2)
    tmp = file.with_suffix(".part.npz")
    np.savez(tmp, **out)
    tmp.replace(file)
    info.update(config=cfg, exit=0, hardware=False, fresh_targets=int(take.sum()*7),
                new_targets_sha=hashlib.sha256(y.tobytes()).hexdigest(), sha256=plant.digest(file))
    record(marker, info)
    return info


def main(fold):
    root, size = CASES[fold]
    code = signature()
    if fold == "repeat":
        frozen = json.loads(FREEZE.read_text())
        check(frozen["code"] == code and frozen["dev"] == plant.digest(WORK/"dev.done")
              and frozen["menu"] == list(MENU) and frozen["scorer"] ==
              plant.digest(Path(__file__).with_name("p13_contact_menu_score.py")), "menu lock missing")
    check(h.jax.devices()[0].platform == "cpu", "CPU only")
    with locked(WORK):
        legacy = legacy_predict()
        plant.WORK = WORK/"kernels"
        items = []
        for i in range(0, size, BLOCK):
            start = time.monotonic()
            record(WORK/"heartbeat.json", dict(code=code, fold=fold, block=i, total=size,
                                              updated=now(), hardware=False))
            try:
                items.append(process(i, fold, root, legacy, code))
            except Exception as e:
                record(WORK/f"failed_{time.time_ns()}.json", dict(error=repr(e), updated=now(), block=i))
                raise
            print(fold, i+BLOCK, "/", size, round(time.monotonic()-start, 3), "s", flush=True)
        record(WORK/f"{fold}.done", dict(code=code, exit=0, jobs=items, root=root,
                                        lock=plant.digest(FREEZE) if fold == "repeat" else None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=CASES)
    main(p.parse_args().fold)
