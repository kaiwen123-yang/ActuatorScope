"""L5 deployment diagnostic on L1 validation data. Never reads calibration."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p11_family import WORK, load, digest as file_sha, simulate, start
from p11_physics import select, refine, history, norm
import p11_family
import p11_physics
from study import digest, encode, atomic, heartbeat, csv_bytes
from host import distribution

EPS = .02
CONFIG = (1, 4, 8)
LIMIT = 3


def fit(rx):
    params = select(rx, "known", 8)
    params[:1] = refine(rx, params[:1])
    x, _, residual = history(np.repeat(rx, 8, axis=0), params)
    return params, x, norm(residual)


def cached(rx, params, expected):
    # This tests packet-boundary exactness given the same hypotheses. It
    # does not reduce or erase the measured cost of finding those hypotheses.
    cmd = np.repeat(rx[..., 0], len(params), axis=0)
    state = start(cmd)
    for lo in range(0, cmd.shape[1], 17):
        state = simulate(state, params, cmd[:, None, lo:lo+17])[1][:, 0]
    np.testing.assert_array_equal(state, expected)


def evaluate(x, p, plan, gain):
    n = len(x)
    u = np.broadcast_to(plan, (n, *plan.shape))
    k = np.broadcast_to(gain, (n, *gain.shape))
    return simulate(x, p, u, k)[0]


def costs(y, w, r):
    j = np.sqrt(np.mean((y-r)**2, axis=-1))
    return 1000 * (w @ j)


def ruler(x, p, plan, gain):
    """One-sided local derivative for each independent plan direction.

    T1 gains span one direction. T2--T4 are three symmetric pairs. The
    base, all probe costs, and all three refinement calls are charged.
    """
    if gain.max() > 0:
        idx = [0, 6]
    else:
        idx = [0, 1, 3, 5]
    tiny = plan[:1] + EPS * (plan[idx] - plan[:1])
    probes = evaluate(x, p, tiny, gain[idx]*EPS)
    anchor = probes[:, :1]
    change = (probes[:, 1:]-anchor)/EPS
    if len(idx) == 2:
        return anchor + change*(gain[None, :, None]/gain[6]), len(idx)
    rough = np.repeat(anchor, 7, axis=1)
    rough[:, 1::2] += change
    rough[:, 2::2] -= change
    return rough, len(idx)


def case(rx, plan, gain, r, check):
    if gain.max() == 0:
        np.testing.assert_allclose(plan[1::2]-plan[0], plan[0]-plan[2::2], atol=1e-12)
    now = time.perf_counter_ns
    start_ns = now()
    p, z, s = fit(rx)
    fit_ns = now()-start_ns
    if check:
        cached(rx, p, z)
    records = {}
    full = None
    for n in CONFIG:
        x, params = z[:n], p[:n]
        w = np.exp(-.5 * (s[:n]-s[:n].min()))
        w /= w.sum()
        for count in (3, 7):
            t = now()
            y = evaluate(x, params, plan[:count], gain[:count])
            j = costs(y, w, r)
            precise = j.argmin()
            ns = now()-t
            records[f"{n}_full{count}"] = (precise, ns, 0, 0, 0., 0., count)
        full = y
        t = now()
        approx, probes = ruler(x, params, plan, gain)
        fast = costs(approx, w, r)
        keep = np.argsort(fast, kind="stable")[:LIMIT]
        k_ns = now()-t
        t = now()
        refined = evaluate(x, params, plan[keep], gain[keep])
        best = keep[costs(refined, w, r).argmin()]
        fine_ns = now()-t
        np.testing.assert_array_equal(refined, y[:, keep])
        records[f"{n}_approx"] = (keep[0], k_ns, k_ns, 0, np.abs(fast-j).mean(),
                                  j[keep[0]]-j[precise], probes)
        records[f"{n}_rerank"] = (best, k_ns+fine_ns, k_ns, fine_ns, np.abs(fast-j).mean(),
                                  j[best]-j[precise], probes+LIMIT)
    return fit_ns, records, full


def verified_base():
    path = WORK / "validation_physics.npz"
    tag = json.loads(path.with_suffix(".done").read_bytes())
    if (tag["output"] != file_sha(path) or tag["data"] != file_sha(WORK/"validation.npz") or
            tag["code"] != file_sha(Path(p11_physics.__file__)) or
            tag["source"] != file_sha(Path(p11_family.__file__))):
        raise ValueError("unverified validation cache")
    with np.load(path, allow_pickle=False) as f:
        return f["base"]


def predictions(out, job, n, resume):
    raw = load("validation")
    base = verified_base()
    # One untimed warm-up with the same rollout sizes.
    names = ("rx", "plan", "gain", "ref")

    def inputs(i):
        return raw["rx"][i:i+1], raw["plan"][i], raw["gain"][i], raw["ref"][i]
    case(*inputs(0), True)
    lines = []
    for offset in range(0, n*8, 32):
        path = out / f"batch_{offset:04d}.json"
        done = path.with_suffix(".done")
        end = min(n*8, offset+32)
        signature = dict(config=job["config_sha256"], start=offset, stop=end)
        if done.exists():
            if (not resume or json.loads(done.read_bytes()) !=
                    dict(signature, sha256=file_sha(path), exit=0)):
                raise ValueError("changed prediction batch")
        else:
            block = []
            for i in range(offset, end):
                fit_ns, records, forecast = case(*inputs(i), True)
                np.testing.assert_array_equal(forecast.astype(np.float32), base[i])
                block.append(dict(case=i, fit_ns=fit_ns, results=records))
            atomic(path, encode(block))
            atomic(done, encode(dict(signature, sha256=file_sha(path), exit=0)))
        lines.extend(json.loads(path.read_bytes()))
        job["last_checkpoint"] = path.name
        print("checked", end, "validation histories", flush=True)
    assert [x["case"] for x in lines] == list(range(n*8))
    lock = dict(predict_sha256=digest(encode(lines)), cases=len(lines), config=job["config_sha256"],
                keys=names, input_roles="past, preplanned position, gains, reference")
    atomic(out / "choices.lock.json", encode(lock))
    return lines, lock


def score(lines, lock):
    assert lock["predict_sha256"] == digest(encode(lines))
    raw = load("validation", private=True)
    n = len(lines)
    ids = raw["parent"][:n]
    assert np.array_equal(ids, np.repeat(np.arange(512, 512+n//8), 8))
    cost = 1000*np.sqrt(np.mean((raw["labels"][:n]-raw["ref"][:n, None])**2, axis=-1))
    fit = np.array([row["fit_ns"] for row in lines])/1.e6
    records = {k: np.array([row["results"][k] for row in lines]) for k in lines[0]["results"]}
    output = []
    rng = np.random.default_rng(111217)
    for task in (0, 1, 2, 3, 4):
        select_task = np.ones(n, bool) if task == 0 else (1 + ids % 4 == task)
        mask = np.flatnonzero(select_task)
        count = len(mask)//8
        draws = rng.integers(count, size=(10000, count))
        for key, block in records.items():
            m, method = key.split("_")
            picked, elapsed, kernel, fine, mae, gap, calls = block[mask].T
            ref_choice = records[f"{m}_full7"][mask, 0].astype(int)
            err = cost[mask, picked.astype(int)]
            d = (err-cost[mask, ref_choice]).reshape(-1, 8).mean(1)
            lo, hi = np.quantile(d[draws].mean(axis=1), [.025, .975])
            output.append(dict(task=task, hypotheses=m, path=method, histories=len(mask),
                               parents=count, tracking_mrad=err.mean(),
                               regret7_mrad=(err-cost[mask].min(1)).mean(),
                               delta_full=d.mean(), lo=lo, hi=hi,
                               choice_changes=int((picked != ref_choice).sum()),
                               model_miss=int((gap > 1e-8).sum()) if method in
                               ("approx", "rerank") else "NA",
                               model_gap_mrad=gap.mean() if method in ("approx", "rerank") else "NA",
                               fast_mae=mae.mean() if method in ("approx", "rerank") else "NA",
                               per_mode_calls=calls.mean(),
                               fit96_p50_ms=np.median(fit[mask]), fit96_p99_ms=np.quantile(fit[mask], .99),
                               kernel_p50_ms=np.median(kernel)*1e-6, fine_p50_ms=np.median(fine)*1e-6,
                               **distribution(elapsed*1e-6),
                               total_p99_ms=np.quantile(fit[mask]+elapsed*1e-6, .99)))
    return output


def run(out, n, resume):
    if n not in (4, 128):
        raise ValueError("choose a 4-parent warm-up or the 128-parent development validation set")
    if os.getenv("AS_THREADS") != "1":
        raise ValueError("use AS_THREADS=1 for single-stream timing")
    out.mkdir(exist_ok=True, parents=True)
    conf = dict(code=file_sha(Path(__file__)), data=file_sha(WORK/"validation.npz"),
                physical=file_sha(WORK/"validation_physics.npz"), numpy=np.__version__,
                parents=n, hardware_feedback=False, threads=1)
    job = dict(status="running", config_sha256=digest(encode(conf)))
    with heartbeat(out, job):
        atomic(out / "config.json", encode(conf))
        lines, lock = predictions(out, job, n, resume)
        result = score(lines, lock)
        data = csv_bytes(result)
        atomic(out / "p11_control_family.csv", data)
        atomic(out / "summary.json", encode(dict(job, status="passed", exit=0, **lock,
                                                results=len(result), output=digest(data))))
        print("PASS", lock["cases"], "histories", lock["predict_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--parents", type=int, default=128)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    run(args.out, args.parents, args.resume)
