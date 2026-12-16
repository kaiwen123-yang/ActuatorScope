"""AS-P12HF. Restore hidden reference dynamics, keeping fresh AS-P12H packet times.

The H histories are regenerated only for changed physical laws. The original
motion, seven menus, measurement and release rules remain locked. CPU only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import p12_alt as base
import p12_alt_score as gates
from p12_alt import BLOCK, CASES, ROOT, check, jax, np, phys, plant
from p11_dag import locked, now, record

WORK = ROOT/"local/p12/filter"
VARIANTS = ("direct", "filter", "rate", "native")


def signature():
    deps = [Path(__file__), Path(base.__file__), Path(gates.__file__)]
    return hashlib.sha256((base.code_hash()+"".join(plant.digest(p) for p in deps)).encode()).hexdigest()


def design(ids, direction, variant):
    # Read the P11D original training draws, not responses. All interventions
    # leave sign, timing, thermal model and the other parameters untouched.
    raw = base.design(ids, direction)
    param = raw[1]
    setting = np.concatenate([plant.design(int(pid))[1][:, 10:13] for pid in ids])
    if variant in ("filter", "native"):
        param[:, 10] = setting[:, 0]
    if variant in ("rate", "native"):
        param[:, 11:13] = setting[:, 1:3]
    return raw


def intervention(ids, direction, held, variant):
    # Bind only the pre-trajectory input generator while calling the exact H runner.
    # All reference states and integrators start at rest and emerge from propagation.
    inputs = design(ids, direction, variant)
    with patch.object(base, "design", return_value=inputs):
        return base.make_cases(ids, direction, held)


def infer(tape, plan, gain, held):
    """One G0 estimator for all reference laws, including the direct control.

    Identical observable channel indices and 120 ms window to H. G0 may know
    the external constraint. It is never told which filter or rate law ran.
    """
    u = tape[:, :, 0]
    n, h = u.shape
    check(tape.shape[1:] == (120, 6), "history permissions")
    x = plant.start(u)
    x[:, 0] = tape[:, 0, 1]
    x[:, 1] = tape[:, 0, 2].clip(-15., 15.)
    x[:, 2] = x[:, 0]-.5994*tape[:, 0, 5]/160
    x[:, 4] = tape[:, 0, 5]
    stamp = np.arange(h)-np.rint(tape[:, :, 3]*1000).astype(int)
    keep = (stamp >= 0) & (tape[:, :, 4] == 0)
    observed = tape[:, :, [1, 5]]

    def obj(p):
        cut, tr = base.history(x, p, u, held)
        y = tr[np.arange(n)[:, None], stamp.clip(0), :2]
        residual = np.where(keep[..., None], (y-observed)/[.0006, .08], 0.)
        return phys.norm(residual), cut

    bank = phys.catalog("known")
    scores = np.stack([obj(np.tile(p, (n, 1)))[0] for p in bank])
    guess = bank[scores.argmin(0)].copy()
    score = scores.min(0)
    for step in (.22, .09):
        for col, low, high in ((0, 16.8, 39.2), (4, .0033, .0087), (3, 1.701, 3.969),
                               (1, .39, .91), (5, 110., 320.), (10, .22, 1.), (15, .6, 1.4)):
            start = guess[:, col].copy()
            best = start.copy()
            for sign in (-1, 1):
                guess[:, col] = np.clip(start+sign*step*plant.P0[col], low, high)
                error, _ = obj(guess)
                use = error < score
                best[use] = guess[use, col]
                score = np.minimum(error, score)
            guess[:, col] = best
    _, end = obj(guess)
    return plant.simulate(end, guess, plan, gain)[0].astype("f"), guess


def pack(data, estimate, old):
    """Only the scorer sees latent states, settings, clipping flags and future labels."""
    stats = gates.summary(data)
    rx, cut = data["rx"], data["cut"]
    check(np.array_equal(rx[:, :, 0], old["rx"][:, :, 0])
          and np.array_equal(rx[:, :, [3, 4, 6, 7]], old["rx"][:, :, [3, 4, 6, 7]])
          and np.array_equal(data["ref"], old["ref"]), "unmatched inputs")
    check(np.all((rx[:, 3:, 3] >= .001) & (rx[:, 3:, 3] <= .003)), "clock changed")
    same_param = np.all(data["params"] == old["params"], axis=1)
    np.testing.assert_array_equal(data["labels"][same_param], old["labels"][same_param])
    values = cut[::2]-cut[1::2]
    others = np.ones(19, dtype=bool)
    others[[5, 6, 7, 10]] = False
    same = np.all(values[:, others] == 0, axis=1)
    integral = values[:, 5] != 0
    memory = np.any(values[:, [6, 7, 10]] != 0, axis=1)
    # When other coordinates match exactly: 0 none, 1 reference, 2 integral, 3 both.
    code = np.where(same, memory.astype(int)+2*integral, 4)
    check(np.array_equal(data["labels"][::2][code == 0], data["labels"][1::2][code == 0]),
          "equal state changed its response")
    for name in ("G0", "G1"):
        cost = plant.rms(data[name]-data["ref"][:, None])
        chosen = cost.argmin(1).reshape(-1, 2)
        stats[name+"_action"] = chosen
        stats[name+"_switch"] = chosen[:, 0] != chosen[:, 1]
    stats.update(state=code, filter_gap_mrad=abs(values[:, 10])*1000,
                 position_gap_mrad=abs(values[:, 6])*1000, velocity_gap_rad_s=abs(values[:, 7]),
                 speed=data["params"][::2, 11], alpha=data["params"][::2, 10],
                 accel=data["params"][::2, 12], alpha_est=estimate[:, 10].reshape(-1, 2),
                 speed_est=estimate[:, 11].reshape(-1, 2), accel_est=estimate[:, 12].reshape(-1, 2),
                 unchanged=same_param[::2])
    return stats


def previous(case, start, source):
    path = base.WORK/case/f"block_{start:03}.npz"
    check(source["exit"] == 0 and source["begin"] == start and source["case"] == case
          and source["signature"] == base.code_hash() and plant.digest(path) == source["sha256"]
          and json.loads(path.with_suffix(".done").read_text()) == source, "AS-P12H evidence")
    with np.load(path, allow_pickle=False) as old:
        return {k: old[k] for k in old.files}


def block(case, variant, start, refs, step, legacy, code):
    path = WORK/case/f"{variant}_{start:03}.npz"
    path.parent.mkdir(exist_ok=True)
    done = path.with_suffix(".done")
    info = dict(case=case, version=variant, begin=start, count=BLOCK,
                source=refs["sha256"], code=code)
    if done.is_file():
        receipt = json.loads(done.read_text())
        check(all(receipt[k] == v for k, v in info.items()) and receipt["exit"] == 0
              and plant.digest(path) == receipt["sha256"], "old or altered filter cache")
        return receipt
    check(not path.exists(), "orphan block, inspect it first")
    direction, constrained = CASES[case]
    held = step if constrained else None
    original = previous(case, start, refs)
    ids = np.arange(start, start+BLOCK)
    data = dict(original) if variant == "direct" else intervention(ids, direction, held, variant)
    check(np.array_equal(data["parent"], np.repeat(ids, 8)), "wrong split")
    window = data["rx"][:, -120:, :6]
    args = (window, data["plan"], data["gain"])
    data["G0"], estimate = infer(*args, held)
    if variant != "direct":
        data["G1"] = np.asarray(legacy(*(a.astype("f") for a in args)))
    check(np.isfinite(data["G0"]).all() and np.isfinite(data["G1"]).all(), "invalid rollout")
    stats = pack(data, estimate, original)
    tmp = path.with_suffix(".pending.npz")
    np.savez(tmp, **stats)
    tmp.replace(path)
    def sha(key):
        return hashlib.sha256(data[key].tobytes()).hexdigest()
    info.update(exit=0, sha256=plant.digest(path), input_sha=sha("rx"), plan_sha=sha("plan"),
                labels_sha=sha("labels"), predicted_sha=sha("G0"), legacy_sha=sha("G1"))
    record(done, info)
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parents", type=int, choices=(32, 128, 512), required=True)
    args = cli.parse_args()
    base.jax.config.update("jax_default_matmul_precision", "highest")
    check(jax.devices()[0].platform == "cpu", "CPU only")
    legacy = jax.jit(jax.vmap(lambda x, u, g: base.p11_wide.one(x, u, g)[0][0]))
    plant.WORK = base.WORK/"free_kernel"
    with locked(WORK):
        code = signature()
        stage = (base.WORK/"completed_512.json")
        previous_jobs = json.loads(stage.read_text())
        check(previous_jobs["exit"] == 0 and previous_jobs["signature"] == base.code_hash(),
              "run AS-P12H first")
        kernel = base.compile_history()
        jobs = []
        for begin in range(0, args.parents, BLOCK):
            t0 = time.monotonic()
            for case in CASES:
                parent = previous_jobs["cases"][case][begin//BLOCK]
                for version in VARIANTS:
                    jobs.append(block(case, version, begin, parent, kernel, legacy, code))
                    record(WORK/"heartbeat.json", dict(time=now(), case=case, version=version,
                           parents=args.parents, code=code, completed=len(jobs), hardware=False))
            print(begin+BLOCK, "/", args.parents, round(time.monotonic()-t0, 3), "s", flush=True)
        record(WORK/f"done_{args.parents}.json", dict(code=code, exit=0, tasks=jobs,
               hardware=False, source=plant.digest(stage)))


if __name__ == "__main__":
    main()
