"""AS-P14I. Independent receiver clocks with a frozen seven-action HM menu. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns, time_ns
from unittest.mock import patch

import p13_contact_menu as hm
import p14_clock_views as views
from p13_contact import BLOCK, ROOT, check, np, plant, locked, now, record, digest, legacy_predict

WORK = ROOT/"local/p14/clock"
LOCK = ROOT/"results/p14_clock_lock.json"
SPLITS = {"pilot": (14121631, 32), "dev": (14121631, 512), "repeat": (14121632, 2048)}
NAMES = ("legacy",)+views.METHODS


def signature():
    original = json.loads(hm.FREEZE.read_text())
    check(original["code"] == hm.signature() and original["menu"] == list(hm.MENU), "wrong HM lock")
    return digest((hm.signature(), plant.digest(hm.FREEZE), plant.digest(Path(__file__)),
                   plant.digest(Path(views.__file__)), SPLITS))


def acquisition(d, ids, root):
    """Generate the two packet transports. Simulation-only timestamps stay out of bare data."""
    records, stamps, events = [], [], []
    for i, pid in enumerate(ids):
        z = slice(i*8, i*8+8)
        hist = d["hist"][z]
        with patch.object(hm.hp, "SEED", root):
            obs, stamp = hm.hp.reception(hist, d["rx"][z], int(pid), True, True)
        # Same sample-indexed readout noise, but now *every* source sample
        # has a packet and independent bounded arrival. Order by receipt, not by source.
        rng = np.random.default_rng([root, int(pid), 9])
        alt = np.random.default_rng([root, int(pid), 71])
        delay = rng.integers(1, 4, (4, 240)).repeat(2, 0)
        noise = rng.normal(0, .15, (4, 240, 2)).repeat(2, 0)
        delay[1::2, 200:] = alt.integers(1, 4, (4, 240))[:, 200:]
        noise[1::2, 200:] = alt.normal(0, .15, (4, 240, 2))[:, 200:]
        quantum = obs[:, :, 6:7]*np.array([1., 100.])
        sample = np.rint(hist[:, :, :2]/quantum + noise)*quantum
        np.testing.assert_array_equal(sample[np.arange(8)[:, None], stamp][:, 3:],
                                      obs[:, 3:][:, :, [1, 5]])
        source = np.broadcast_to(np.arange(240), delay.shape)
        arrival = source+delay
        order = np.argsort(arrival, kind="stable", axis=1)
        p = np.concatenate([arrival[:, :, None], source[:, :, None], sample], axis=2)
        p = p[np.arange(8)[:, None], order]
        p[p[:, :, 0] >= 240] = -1
        records.append(obs)
        events.append(p)
        stamps.append(stamp)
    raw, source, fifo = map(np.concatenate, (records, stamps, events))
    np.testing.assert_array_equal(raw[::2, :200], raw[1::2, :200])
    np.testing.assert_array_equal(raw[::2, -12:, 0], raw[1::2, -12:, 0])
    check(((raw[::2, 200:228, 0] != raw[1::2, 200:228, 0]).all(1)).all(), "missing order")
    # Incomplete startup measurements are held, never treated as fresh.
    source[:, :3] = -1
    bare = np.ascontiguousarray(raw[:, :, [0, 1, 5, 6]])
    return raw, bare, source, fifo


def forward(name, bare, source, packets):
    if name in views.UNSTAMPED:
        return views.transform(name, bare)
    if name in views.STAMPED:
        return views.transform(name, bare, stamps=source)
    # Reliable receiver cannot inspect the independent latest-only feedback stream.
    return views.fifo(bare[:, :, 0], bare[:, :, 3], packets, int(name[-1]))


def validate(name, view, bare, source, packets):
    """Check each disclosure boundary using single-stream and prefix replay."""
    idx = slice(0, 8)
    check(np.isfinite(view.tape).all(), "non-finite receiver output")
    for end in (123, 200, 231, 239):
        visible = packets[idx].copy()
        visible[visible[:, :, 0] >= end] = -1.
        rebuilt = forward(name, bare[idx, :end], source[idx, :end], visible)
        for a, b in zip(rebuilt, view):
            np.testing.assert_array_equal(a, b[idx, :end])
    # Source and packet metadata are unavailable to the unknown-clock path.
    # Deliberately remove them. The function must still replay identically.
    alt = (forward(name, bare[idx], None, None) if name in views.UNSTAMPED
           else forward(name, bare[idx].copy(), source[idx], packets[idx]))
    for a, b in zip(alt, view):
        np.testing.assert_array_equal(a, b[idx])
    one = forward(name, bare[:1], source[:1], packets[:1])
    for a, b in zip(one, view):
        np.testing.assert_array_equal(a, b[:1])
    if name.startswith("thin"):
        selected = source[view.valid].reshape(len(source), -1)
        check((np.diff(selected, axis=1) > 0).all(), "reused a held sample")
    if name == "fifo3":
        check(view.valid[:, 3:].all(), "missing bounded delivery")
    if name in views.UNSTAMPED:
        check(not view.tape[:, :, 7].any(), "unknown clock leak")


def truth(d):
    params, cut, plan, gain = (d[k] for k in ("params", "cut", "plan", "gain"))
    y = plant.simulate(cut, params, plan, gain)[0]
    test = plant.simulate(cut, params, plan[:, ::-1], gain[:, ::-1])[0]
    np.testing.assert_array_equal(y, test[:, ::-1])
    changed = (plan != plan[:, :1]) | (gain != gain[:, :1])[:, :, None]
    first = np.where(changed.any(-1), changed.argmax(-1), 200)
    prefix = np.arange(200) < (first+params[:, 7, None])[:, :, None]
    check(np.all((y == y[:, :1]) | ~prefix), "branch prefix")
    J = plant.rms(y-d["ref"][:, None]).reshape(-1, 2, 7)
    effect = y[:, 1:]-y[:, :1]
    half = .5*plant.rms(effect[::2]-effect[1::2]).mean(1)
    aa = []
    for k, rng in enumerate(d["streams"]):
        sl = slice(8*k, 8*k+8)
        x = y[sl, 0]
        z = x+rng.uniform(-.35, .35, (2, 8, 1))*np.gradient(x, axis=1)+rng.normal(0., .00008, (2, 8, 200))
        step = d["unit"][k, :, None]
        aa.append(np.diff(plant.rms(np.rint(z/step)*step-d["ref"][sl]), axis=0)[0])
    return dict(J=J, aa=np.concatenate(aa).reshape(-1, 2), half=half,
                forced=J.mean(1).min(-1)-J.min(-1).mean(1),
                law=np.array(["PD", "PID", "cascade"])[params[::2, 8].astype(int)]), y


def equal(history, units):
    diff = np.abs(history[::2]-history[1::2])
    bound = np.zeros((len(diff), 1, 8))
    bound[:, 0, [1, 2, 5]] = units[::2, None]*np.array([2., 4000., 200.])
    return (diff == 0).all((1, 2)), (diff <= bound+1e-12).all((1, 2))


def comparison(name, result, source, units):
    out = {}
    for reduced in (False, True):
        short, ready, floor, safe = views.project(result, name, reduced)
        valid = ready[::2] & ready[1::2]
        exact, near = equal(short, units)
        # The two sent command paths differ on every tick from 200 through 227.
        # Only the short observer's memory definition changes, never the causal plant.
        start = np.minimum(floor[::2], floor[1::2])
        lower = np.minimum(safe[::2], safe[1::2])
        tag = "inner" if reduced else "outer"
        out[tag+"_ready"] = valid
        out[tag+"_support"] = start
        out[tag+"_lower"] = lower
        out[tag+"_exact"] = exact & valid
        out[tag+"_approx"] = near & valid
        check((start[valid] >= 200).all() or not valid.any(), "implausible sensor gap")
        if reduced:
            check((lower[valid] >= 228).all(), "order may enter reduced support")
    # Reuse and age below are checked after the projection, never fitted features.
    accepted = result.valid[:, -10:]
    if name in views.UNSTAMPED:
        chosen = np.where(accepted, np.arange(230, 240), -1)
        previous = np.maximum.accumulate(chosen, axis=1)
        prev = np.pad(previous[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
        duplicate = accepted & (prev >= 0) & (views.take(source, prev) == source[:, -10:])
    else:
        duplicate = np.zeros_like(accepted)
    out.update(received=accepted.sum(1), duplicate=duplicate.sum(1),
               projected=result.interpolated[:, -10:].sum(1),
               ready=(result.valid | ~result.schedule)[:, -10:].all(1))
    return out


def compute(d, raw, bare, stamps, fifo, legacy, costs, testing):
    unit = bare[:, -1, 3]
    # Legacy matching is a diagnostic on the old eight-column contract.
    # No estimate or policy is allowed to use its unverifiable repeat metadata.
    exact, near = equal(raw[:, -10:], unit)
    out = dict(legacy_exact=exact, legacy_approx=near)
    for name in views.METHODS:
        view = forward(name, bare, stamps, fifo)
        if testing:
            validate(name, view, bare, stamps, fifo)
        timed = []
        for i in range(0, len(raw), 8):
            t0 = perf_counter_ns()
            forward(name, bare[i:i+1], stamps[i:i+1], fifo[i:i+1])
            timed.append(perf_counter_ns()-t0)
        history = view.tape
        own = comparison(name, view, stamps, unit)
        t0 = perf_counter_ns()
        actions = hm.predict(history, d["plan"], d["gain"], d["ref"], legacy)
        own.update(infer_ns=np.array([perf_counter_ns()-t0]), adapter_ns=np.array(timed))
        for method, choice in actions.items():
            j = choice.reshape(-1, 2)
            selected = np.take_along_axis(costs, j[..., None], axis=2)[:, :, 0]
            own[method] = (selected-costs.min(2)).mean(1)
            own[method+"_choice"] = j
        out.update({name+"_"+key: value for key, value in own.items()})
    return out


def block(fold, begin, root, code, legacy):
    group = "dev" if fold == "pilot" else fold
    path = WORK/group/f"block_{begin:04}.npz"
    path.parent.mkdir(exist_ok=True)
    done = path.with_suffix(".done")
    config = dict(code=code, fold=group, begin=begin, n=BLOCK, seed=root)
    if done.is_file():
        meta = json.loads(done.read_text())
        check(meta["cfg"] == config and meta["exit"] == 0 and meta["sha256"] == plant.digest(path),
              "cache changed")
        return meta
    check(not path.exists(), "orphan block")
    ids = np.arange(begin, begin+BLOCK)
    d = hm.raw(ids, root)
    raw, bare, source, fifo = acquisition(d, ids, root)
    values, y = truth(d)
    values.update(pid=ids.repeat(4), phase=1-2*((ids.repeat(4)//4) % 2),
                  sensor_known=raw[::2, -1, 7], clock_duplicates=raw[:, -10:, 4].sum(1))
    values.update(compute(d, raw, bare, source, fifo, legacy, values["J"], begin == 0))
    for method in views.METHODS:
        if method.startswith("thin"):
            check(not values[method+"_duplicate"].any(), "thinned slots reused a sample")
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **values)
    tmp.replace(path)
    meta = dict(cfg=config, exit=0, hardware=False, sha256=plant.digest(path),
                inputs_sha=hashlib.sha256(raw.tobytes()+fifo.tobytes()).hexdigest(),
                plans_sha=hashlib.sha256(d["plan"].tobytes()+d["gain"].tobytes()).hexdigest(),
                labels_sha=hashlib.sha256(y.tobytes()).hexdigest())
    record(done, meta)
    return meta


def main(fold):
    code = signature()
    root, count = SPLITS[fold]
    if fold == "repeat":
        lock = json.loads(LOCK.read_text())
        check(lock["code"] == code and lock["dev"] == plant.digest(WORK/"dev.done") and
              lock["scorer"] == plant.digest(Path(__file__).with_name("p14_clock_score.py")),
              "freeze before replication")
    check(hm.h.jax.devices()[0].platform == "cpu", "CPU only")
    plant.WORK = WORK/"kernels"
    with locked(WORK):
        spec = tuple(np.zeros(shape, np.float32) for shape in
                     ((8*BLOCK, 120, 6), (8*BLOCK, 7, 200), (8*BLOCK, 7)))
        legacy = legacy_predict().lower(*spec).compile()
        jobs = []
        for begin in range(0, count, BLOCK):
            t0 = perf_counter_ns()
            record(WORK/"heartbeat.json", dict(code=code, fold=fold, start=begin, total=count,
                                               hardware=False, updated=now()))
            try:
                jobs.append(block(fold, begin, root, code, legacy))
            except Exception as exc:
                record(WORK/f"failed_{time_ns()}.json", dict(fold=fold, begin=begin, code=code,
                                                           reason=repr(exc), updated=now()))
                raise
            print(fold, begin+BLOCK, "/", count, round((perf_counter_ns()-t0)/1e9, 3), "s", flush=True)
        record(WORK/f"{fold}.done", dict(fold=fold, code=code, seed=root, exit=0, jobs=jobs,
                                        lock=plant.digest(LOCK) if fold == "repeat" else None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=SPLITS)
    main(p.parse_args().fold)
