"""AS-P13H. A same-amplitude pressure-order intervention, using only fresh packets.

Development simulation on Linux. No device drivers, live messages, or motion APIs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["AS_THREADS"] = str(min(3, max(1, int(os.getenv("AS_THREADS", "3")))))
from p12_filter import base, check, gates, infer, jax, np, phys, plant
from p11_dag import locked, now, record
from p12_gate import menu, legacy_predict

ROOT = plant.ROOT
WORK = ROOT/"local/p13/contact"
SEED = 13121631
BLOCK = 32
SPLITS = {"pilot": (0, 32), "dev": (0, 512), "repeat": (512, 1024)}
CASES = ("held_native", "free_native", "held_lowpass", "free_lowpass")
METHODS = ("G1", "G0", "full4", "order", "bit", "erase", "unseen_order")
LOCK = ROOT/"results/p13_contact_lock.json"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def signature():
    files = [Path(__file__), Path(base.__file__), Path(gates.__file__),
             Path(__file__).with_name("p12_filter.py"), Path(__file__).with_name("p12_gate.py")]
    return digest((base.code_hash(), [plant.digest(p) for p in files]))


def design(pid):
    check(0 <= pid < 1024, "development only")
    rng = np.random.default_rng([SEED, pid])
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
    # A and B differ only in the order of these two plateaus. Both start
    # and finish at the midpoint, with matching peak, energy and total variation.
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


def data(ids, hold, native):
    u, params, ref, unit, clock, width, perm = map(np.stack, zip(*(design(int(i)) for i in ids)))
    u, params = u.reshape(-1, 240), params.reshape(-1, 16)
    if not native:
        params[:, 11:13] = [1e4, 1e8]
    init = plant.start(u)
    cut, tape = base.history(init, params, u, hold)
    np.testing.assert_array_equal(cut[:, 11:15], u[:, -4:][:, ::-1])
    packets, plans, gains, rngs = [], [], [], []
    for k, pid in enumerate(ids):
        rng = np.random.default_rng([SEED, int(pid), 9])
        idx = slice(8*k, 8*k+8)
        rx = plant.receive(tape[idx], u[idx], unit[k], clock[k], rng)
        cmd, feedback = menu(1+pid % 4, ref[k], width[k], perm[k], rx)
        packets.append(rx)
        plans.append(cmd)
        gains.append(feedback)
        rngs.append(rng)
    rx, plan, gain = map(np.concatenate, (packets, plans, gains))
    np.testing.assert_array_equal(rx[::2, :200], rx[1::2, :200])
    np.testing.assert_array_equal(rx[::2, -12:, 0], rx[1::2, -12:, 0])
    check(np.all((rx[:, 3:, 3] >= .001) & (rx[:, 3:, 3] <= .003)), "stale packet")
    np.testing.assert_array_equal(plan[::2], plan[1::2])
    np.testing.assert_array_equal(gain[::2], gain[1::2])
    y, _, future = plant.simulate(cut, params, plan, gain, trace=True)
    again = plant.simulate(cut, params, plan[:, ::-1], gain[:, ::-1])[0][:, ::-1]
    np.testing.assert_array_equal(y, again)
    changed = (plan != plan[:, :1]) | (gain != gain[:, :1])[:, :, None]
    first = np.where(changed.any(-1), changed.argmax(-1), 200)
    keep = np.arange(200) < (first+params[:, 7, None])[:, :, None]
    check(np.all((y == y[:, :1]) | ~keep), "effective-time prefix")
    if hold is None:
        full = np.concatenate([u, plan[:, 0]], 1)
        np.testing.assert_array_equal(y[:, 0], plant.simulate(init, params, full[:, None])[0][:, 0, 240:])
    goal = np.repeat(ref[:, 1:], 8, axis=0)
    aa = []
    for k, rng in enumerate(rngs):
        idx = slice(k*8, k*8+8)
        original = y[idx, 0]
        jitter = rng.uniform(-.35, .35, (2, 8, 1))*np.gradient(original, axis=1)
        noisy = original + jitter + rng.normal(0., .00008, (2, 8, 200))
        step = unit[k, :, None]
        aa.append(np.diff(plant.rms(np.rint(noisy/step)*step-goal[idx]), axis=0)[0])
    bounds = np.abs(tape[:, :, 3]) > tape[:, :, 4]
    tau = np.clip(tape[:, :, 3], -tape[:, :, 4], tape[:, :, 4])
    same = bounds[::2] & bounds[1::2] & (tau[::2] == tau[1::2])
    actual = np.clip(future[..., 3], -future[..., 4], future[..., 4])
    return dict(parent=np.repeat(ids, 8), params=params, cut=cut, clip=bounds, rx=rx, plan=plan,
                gain=gain, labels=y, ref=goal, aa=np.concatenate(aa), applied=actual,
                plateau=same[:, 200:].any(1))


def bank_predict(rx, plans, gains, goals, hold):
    """Use complete received history, or fit only the common prefix for order controls."""
    n = len(rx)
    cmd = rx[:, :, 0]
    init = plant.start(cmd)
    bank = phys.catalog("known")
    all_scores, prefix_scores = [], []
    for p in bank:
        _, history = base.history(init, np.tile(p, (n, 1)), cmd, hold)
        residual = phys.residual(rx, history)
        all_scores.append(phys.norm(residual))
        prefix_scores.append(phys.norm(residual[:, :200]))

    def predict(scores, real_cmd):
        errors = np.stack(scores, 1)
        ids = np.argsort(errors, axis=1, kind="stable")[:, :4]
        scores = np.take_along_axis(errors, ids, axis=1)
        weights = 1./(1.+10.*scores)
        weights /= weights.sum(1, keepdims=True)
        cost = np.zeros((n, 7))
        for k in range(4):
            p = bank[ids[:, k]]
            end, _ = base.history(init, p, real_cmd, hold)
            y = plant.simulate(end, p, plans, gains)[0]
            cost += weights[:, k, None]*plant.rms(y-goals[:, None])
        check(np.isfinite(cost).all(), "invalid predicted cost")
        return cost

    # No post-fork feedback. Ablation controls share one estimator fitted
    # before the ordered pair, and differ only in their command-memory summaries.
    np.testing.assert_array_equal(np.stack(prefix_scores)[:, ::2], np.stack(prefix_scores)[:, 1::2])
    bit, erase = cmd.copy(), cmd.copy()
    centre = cmd[:, -1:]
    order = np.sign(cmd[:, 200:201]-centre)
    bit[:, 200:214], bit[:, 214:228] = centre+.14*order, centre-.14*order
    erase[:, 200:228] = centre
    complete = predict(prefix_scores, cmd)
    blinded = complete.reshape(-1, 2, 7).mean(1).repeat(2, axis=0)
    result = {"full4": predict(all_scores, cmd), "order": complete, "bit": predict(prefix_scores, bit),
              "erase": predict(prefix_scores, erase), "unseen_order": blinded}
    for key in ("erase", "unseen_order"):
        np.testing.assert_array_equal(result[key][::2], result[key][1::2])
    return {key: cost.argmin(1) for key, cost in result.items()}


def pack(d, pred):
    s = gates.summary(d)
    for name in METHODS:
        if name in ("G0", "G1"):
            pred[name] = plant.rms(d[name]-d["ref"][:, None]).argmin(1)
        chosen = pred[name].reshape(-1, 2)
        cost = np.take_along_axis(s["J"], chosen[:, :, None], axis=2)[:, :, 0]
        s[name+"_action"] = chosen
        s[name+"_loss"] = (cost-s["J"].min(2)).mean(1)
        s[name+"_tracking"] = cost.mean(1)
        if name in ("G0", "G1"):
            np.testing.assert_allclose(s[name], s[name+"_loss"], atol=1e-12)
    delta = d["cut"][::2]-d["cut"][1::2]
    other = np.ones(19, bool)
    other[[5, 6, 7, 10]] = False
    same = (delta[:, other] == 0).all(1)
    reference = np.any(delta[:, [6, 7, 10]] != 0, 1)
    integral = delta[:, 5] != 0
    code = np.where(same, reference.astype(int)+2*integral, 4)
    effort = d["applied"][::2] != d["applied"][1::2]
    motion = d["labels"][::2] != d["labels"][1::2]
    initial = lambda m: np.where(m.any(-1), m.argmax(-1), 200)
    check(np.all(initial(motion)[same] >= initial(effort)[same]), "movement before torque")
    s.update(state=code, speed=d["params"][::2, 11], accel=d["params"][::2, 12],
             held_plateau=d["plateau"], orientation=1-2*((s["pid"]//4) % 2),
             ref_gap_mrad=np.abs(delta[:, 6])*1000, v_gap_rad_s=np.abs(delta[:, 7]))
    return s


def process(name, begin, kernel, legacy, code):
    path = WORK/name/f"block_{begin:04}.npz"
    path.parent.mkdir(exist_ok=True)
    done = path.with_suffix(".done")
    cfg = dict(code=code, name=name, begin=begin, parents=BLOCK, root=SEED)
    if done.is_file():
        manifest = json.loads(done.read_text())
        check(manifest["config"] == cfg and manifest["exit"] == 0
              and manifest["sha256"] == plant.digest(path), "old or corrupted contact cache")
        return manifest
    check(not path.exists(), "orphan data block, inspect it first")
    constrained, reference = name.split("_")
    hold = kernel if constrained == "held" else None
    ids = np.arange(begin, begin+BLOCK)
    d = data(ids, hold, reference == "native")
    rx, plan, gain = d["rx"][:, :, :6], d["plan"], d["gain"]
    window = rx[:, -120:]
    d["G0"], _ = infer(window, plan, gain, hold)
    d["G1"] = np.asarray(legacy(*(v.astype("f") for v in (window, plan, gain))))
    check(np.isfinite(d["G0"]).all() and np.isfinite(d["G1"]).all(), "regret prediction")
    pred = bank_predict(rx, plan, gain, d["ref"], hold)
    values = pack(d, pred)
    raw = {k: hashlib.sha256(d[k].tobytes()).hexdigest() for k in
           ("rx", "plan", "ref", "params", "labels", "G0", "G1")}
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **values)
    tmp.replace(path)
    metadata = dict(config=cfg, sha256=plant.digest(path), raw=raw, hardware=False, exit=0)
    record(done, metadata)
    return metadata


def run(fold):
    start, end = SPLITS[fold]
    code = signature()
    if fold == "repeat":
        lock = json.loads(LOCK.read_text())
        check(lock["code"] == code and lock["dev"] == plant.digest(WORK/"dev.done")
              and lock["scorer"] == plant.digest(Path(__file__).with_name("p13_contact_score.py")),
              "freeze development rules before the repeat")
    check(jax.devices()[0].platform == "cpu", "CPU required")
    legacy = legacy_predict()
    base.WORK = WORK/"kernels"
    base.WORK.mkdir(parents=True, exist_ok=True)
    plant.WORK = base.WORK/"free"
    with locked(WORK):
        kernel = base.compile_history()
        jobs = []
        for i in range(start, end, BLOCK):
            begin = time.monotonic()
            for name in CASES:
                record(WORK/"heartbeat.json", dict(code=code, fold=fold, block=i, case=name,
                       updated=now(), done=len(jobs), hardware=False))
                try:
                    jobs.append(process(name, i, kernel, legacy, code))
                except Exception as exc:
                    record(WORK/f"{fold}_failed_{time.time_ns()}.json",
                           dict(fold=fold, case=name, block=i, reason=repr(exc), updated=now()))
                    raise
            print(fold, i+BLOCK, "/", end, round(time.monotonic()-begin, 3), "s", flush=True)
        record(WORK/f"{fold}.done", dict(fold=fold, root=SEED, code=code, jobs=jobs,
                                         lock=plant.digest(LOCK) if fold == "repeat" else None, exit=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=SPLITS)
    run(parser.parse_args().fold)
