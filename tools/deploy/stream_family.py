"""Incremental version of L1's 96 hypotheses, benchmarked on validation only."""
import argparse
import json
import os
from pathlib import Path
import time

from family_control import (
    CONFIG, WORK, load, file_sha, simulate, start, refine, history, norm, evaluate, costs,
    digest, encode, atomic, heartbeat, csv_bytes, distribution, verified_base, np,
)
from p11_family import H
from p11_physics import catalog

CANDIDATES = catalog("known")


def update(rx, state, memory, residuals, t):
    # Packet t contributes its own issued target, even if telemetry is held.
    u = np.full((len(CANDIDATES), 1, 1), rx[0, t, 0])
    _, z, trace = simulate(state, CANDIDATES, u, trace=True)
    memory[:, t] = trace[:, 0, 0, :2]
    source = t - int(np.rint(1000*rx[0, t, 3]))
    if source >= 0 and rx[0, t, 4] == 0:
        residuals[:, t] = (memory[:, source] - rx[0, t, [1, 5]])/[.0006, .08]
    return z[:, 0]


def trial(rx, plan, gain, ref, base):
    now = time.perf_counter_ns
    # All 96 states are driven solely by emitted history, one slot at a time.
    x = start(np.full((len(CANDIDATES), 1), rx[0, 0, 0]))
    memory = np.empty((len(x), H, 2))
    residuals = np.zeros_like(memory)
    latency = np.empty(H)
    for t in range(H):
        a = now()
        x = update(rx, x, memory, residuals, t)
        latency[t] = now()-a
    a = now()
    energy = norm(residuals)
    ids = np.argsort(energy, kind="stable")[:8]
    params, z, s = CANDIDATES[ids], x[ids], energy[ids]
    last_ns = now()-a + latency[-1]
    # Audit against a separate full history replay, outside the timing.
    complete, _, errors = history(np.repeat(rx, len(x), axis=0), CANDIDATES)
    np.testing.assert_array_equal(x, complete)
    np.testing.assert_array_equal(residuals, errors)
    result = {}
    for method in ("online", "refit"):
        if method == "refit":
            a = now()
            params[:1] = refine(rx, params[:1])
            z[:1], _, errors = history(rx, params[:1])
            s[:1] = norm(errors)
            refit_ns = now()-a
        else:
            refit_ns = 0
        for m in CONFIG:
            for count in (3, 7):
                a = now()
                w = np.exp(-.5*(s[:m]-s[:m].min()))
                w /= w.sum()
                y = evaluate(z[:m], params[:m], plan[:count], gain[:count])
                j = costs(y, w, ref).argmin()
                elapsed = now()-a + last_ns + refit_ns
                if method == "refit":
                    np.testing.assert_array_equal(y.astype(np.float32), base[:m, :count])
                result[f"{method}_{m}_{count}"] = [j, elapsed]
    return dict(choices=result, last_ns=last_ns, refit_ns=refit_ns, packet_ns=latency.tolist())


def collect(out, n, resume, job):
    raw = load("validation")
    y = verified_base()

    def sample(i):
        return trial(raw["rx"][i:i+1], raw["plan"][i], raw["gain"][i], raw["ref"][i], y[i])

    sample(0)
    results = []
    for a in range(0, n*8, 32):
        path = out / f"online_{a:04d}.json"
        marker = path.with_suffix(".done")
        if marker.exists():
            if not resume or json.loads(marker.read_bytes()) != dict(config=job["config"],
                                                                     sha256=file_sha(path), exit=0):
                raise ValueError("incompatible resume")
        else:
            part = [dict(index=i, **sample(i)) for i in range(a, min(a+32, 8*n))]
            atomic(path, encode(part))
            atomic(marker, encode(dict(config=job["config"], sha256=file_sha(path), exit=0)))
        results.extend(json.loads(path.read_bytes()))
        job["last_checkpoint"] = a
        print("streamed", len(results), "histories", flush=True)
    assert [row["index"] for row in results] == list(range(8*n))
    lock = digest(encode(results))
    atomic(out / "choices.lock.json", encode(dict(prediction=lock, config=job["config"])))
    return results, lock


def summarize(records):
    data = load("validation", private=True)
    n = len(records)
    cost = 1000*np.sqrt(np.mean((data["labels"][:n]-data["ref"][:n, None])**2, axis=-1))
    lag = np.array([row["packet_ns"] for row in records])/1.e6
    fit = np.array([row["refit_ns"] for row in records])/1.e6
    last = np.array([row["last_ns"] for row in records])/1.e6
    picks = {k: np.array([r["choices"][k] for r in records]) for k in records[0]["choices"]}
    draws = np.random.default_rng(111217).integers(n//8, size=(10000, n//8))
    out = []
    for name, values in picks.items():
        method, m, count = name.split("_")
        idx = values[:, 0].astype(int)
        ref = picks[f"refit_{m}_{count}"][:, 0].astype(int)
        error = cost[np.arange(n), idx]
        delta = (error - cost[np.arange(n), ref]).reshape(-1, 8).mean(1)
        lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
        total = values[:, 1] / 1.e6
        out.append(dict(method=method, modes=m, plans=count, parents=n//8, histories=n,
                        tracking_mrad=error.mean(), regret7_mrad=(error-cost.min(1)).mean(),
                        flips=int((idx != ref).sum()), delta_refit=delta.mean(), low=lo, high=hi,
                        packet_count=lag.size, packet_p50=np.median(lag),
                        packet_p99=np.quantile(lag, .99), packet_over_1ms=int((lag>1.).sum()),
                        last_p99=np.quantile(last, .99),
                        refit_p99=np.quantile(fit, .99) if method == "refit" else "NA",
                        over_1ms=int((total > 1.).sum()), over_17ms=int((total > 17.).sum()),
                        **distribution(total)))
    return out


def main(out, n, resume):
    if os.getenv("AS_THREADS") != "1" or n not in (4, 128):
        raise ValueError("use one AS_THREADS worker and 4 or 128 development parents")
    out.mkdir(exist_ok=True, parents=True)
    config = dict(data=file_sha(WORK/"validation.npz"), physical=file_sha(WORK/"validation_physics.npz"),
                  code=file_sha(Path(__file__)), parent_code=file_sha(Path(__file__).with_name("family_control.py")),
                  n=n, numpy=np.__version__)
    info = dict(status="running", config=digest(encode(config)))
    with heartbeat(out, info):
        results, lock = collect(out, n, resume, info)
        report = csv_bytes(summarize(results))
        atomic(out / "p11_control_stream.csv", report)
        atomic(out / "summary.json", encode(dict(info, status="passed", exit=0, inputs=config,
                                                lock=lock, output=digest(report))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parents", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.out, args.parents, args.resume)
