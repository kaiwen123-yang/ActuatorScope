"""Host-side microbenchmark of the gate, separated from simulated tracking outcomes."""
import argparse
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .gate import P, check, decisions, digest, pin, read, scores
from .run import atomic, collect, native


def test(work):
    lock = read(work/"calibration.lock")
    m = read(work/"protocol.lock")
    endpoint = Path(__file__).with_name("guard.cpp")
    check(digest(endpoint) == m["code"]["guard.cpp"], "changed implementation")
    check(digest(work/"weights.npy") == lock["weights"], "weights")
    weights = np.load(work/"weights.npy", allow_pickle=False)
    gate = native(work, weights[1], lock["limits"]["guard"])
    max_error = 0.
    for split in ("cal","evaluation"):
        x = collect(work, split)
        inputs = tuple(x[k] for k in ("gn","bill","task"))
        _, gap, score = scores(*inputs, weights)
        expected = decisions(x["gn"],x["signed"],x["bill"],x["task"],weights,lock["limits"])["guard"]
        out = np.array([gate(t,g,j) for g,j,t in zip(*inputs, strict=True)])
        np.testing.assert_array_equal(out[:,0], expected)
        np.testing.assert_array_equal(out[:,2], gap)
        max_error = max(max_error,float(abs(out[:,1]-score[:,1]).max()))
    check(max_error < 1e-9, "native score error")
    path = work/"timer.npz"
    marker = work/"timer.done"
    settings = dict(code=digest(Path(__file__)), lock=digest(work/"calibration.lock"),
                    evaluation=digest(work/"evaluation"/"set.done"),
                    n=P["ticks"], seed=14121674, warmup=2048)
    if marker.exists():
        info = read(marker)
        check(info["settings"] == settings and info["sha"] == digest(path) and info["exit"] == 0, "timer")
        print("reused timing", info)
        return
    rows = [(int(t),int(g),j) for g,j,t in zip(*inputs, strict=True)]
    rng = np.random.default_rng(settings["seed"])
    for i in rng.integers(len(rows), size=settings["warmup"]):
        gate(*rows[i])
    order = rng.integers(len(rows), size=settings["n"])
    durations = np.zeros(len(order), np.int64)
    for k,i in enumerate(order):
        args = rows[i]
        clock = perf_counter_ns()
        selected, _, _ = gate(*args)
        durations[k] = perf_counter_ns()-clock
        check(selected == expected[i], "nondeterministic action")
    atomic(path, ns=durations)
    stats = dict(settings=settings, sha=digest(path), exit=0, score_error=max_error,
                 affinity=len(os.sched_getaffinity(0)), timing="ctypes plus C++ only; features prepared by gate")
    print("timer", pin(marker, stats), "ns", np.percentile(durations,[50,99,99.9,100]), stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    test(p.parse_args().work)
