"""One-stream x86 replay of the full L1 + L2 raw choice path. No bus access.

Only queue an on-time candidate. Measure an early fit separately from
the full G0 fit. For cases without any ready output, abstain.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p11_family import H, WORK, simulate, start, load, digest as file_sha
from p11_physics import refine, history, norm, tape
from stream_family import update, CANDIDATES
from nx_replay import load_pack, Ort
from host import distribution
from study import atomic, heartbeat, csv_bytes, encode, digest

N = H-17
SCALE = np.array([.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])


def early_fit(rx, residuals):
    """At t=222 fit one prior using no later measurement, command or menu."""
    hidden = np.zeros((1, H, rx.shape[-1]))
    hidden[:, :N] = rx[:, :N]
    hidden[:, N:, 0] = rx[:, N-1:N, 0]
    hidden[:, N:, 4] = 1
    first = norm(residuals[:, :N]).argmin()
    p = refine(hidden, CANDIDATES[first:first+1])
    u = hidden[:, :N, 0]
    z = simulate(start(u), p, u[:, None])[1][:, 0]
    return p, z


def inputs(p, rx, plan, gain, ref):
    d = tape(np.repeat(rx, 4, axis=0), p, np.repeat(plan[None], 4, axis=0),
             np.repeat(gain[None], 4, axis=0))

    def f(a):
        return np.ascontiguousarray(a, np.float32)

    return dict(rx=f(rx[0, -120:]), state=f(f(d["state"])/SCALE), prior=f(d["score"]),
                innovation=f(d["innovation"]), A=f(d["A"]), B=f(d["B"]), events=f(d["events"]),
                base=1000*f(d["base"]), reference=f(1000*ref))


def timed(i, raw, pack, engine):
    rx = raw["rx"][i:i+1]
    plan, gain, ref = (raw[k][i] for k in ("plan", "gain", "ref"))
    now = time.perf_counter_ns
    queue = deque(maxlen=3)
    state = start(np.full((len(CANDIDATES), 1), rx[0, 0, 0]))
    memory = np.empty((len(state), H, 2))
    residuals = np.zeros_like(memory)
    # Times are replayed on a deterministic 1 ms packet clock. Charge any
    # unfinished previous software work to the subsequent slot.
    finish = 0.
    for t in range(H):
        begin = now()
        state = update(rx, state, memory, residuals, t)
        if t == N-1:
            p0, z0 = early_fit(rx, residuals)
        elif t >= N:
            z0 = simulate(z0, p0, rx[:, None, t:t+1, 0])[1][:, 0]
        if t < H-1:
            finish = max(t, finish) + (now()-begin)*1e-6
    debt = max(0., finish-(H-1))
    y0 = simulate(z0, p0, plan[None], gain[None])[0][0]
    queue.append(int(np.mean((y0-ref)**2, axis=-1).argmin()))
    t1 = now()
    scores = norm(residuals)
    p = CANDIDATES[np.argsort(scores, kind="stable")[:4]]
    p[:1] = refine(rx, p[:1])
    z = history(rx, p[:1])[0]
    y1 = simulate(z, p[:1], plan[None], gain[None])[0][0]
    queue.append(int(np.mean((y1-ref)**2, axis=-1).argmin()))
    t2 = now()
    x = inputs(p, rx, plan, gain, ref)
    t3 = now()
    out = engine(x)
    t4 = now()
    if not np.isfinite(out["cost"]).all():
        raise FloatingPointError("invalid output")
    queue.append(int(np.argmin(out["cost"])))
    t5 = now()
    # All reference comparisons are outside the measured inference path.
    for name, value in x.items():
        np.testing.assert_array_equal(value, pack[name][i], err_msg=name)
    np.testing.assert_array_equal(y1.astype("f")*1000, x["base"][0])
    qdiff = np.abs(out["forecast"]-pack["forecast"][i]).max()
    assert qdiff < .005
    early, g0, fork = queue
    cumulative = [debt + (v-begin)*1.e-6 for v in (t1, t2, t5)]
    return dict(index=i, backlog=debt, early_ms=cumulative[0], G0_ms=cumulative[1],
                tape_ms=(t3-t2)*1.e-6, ort_ms=(t4-t3)*1.e-6, fork_ms=cumulative[2],
                early=early, G0=g0, fork=fork, fp32=int(pack["cost"][i].argmin()),
                max_q_mrad=float(qdiff))


def score(rows):
    d = load("validation", private=True)
    n = len(rows)
    j = 1000*np.mean((d["labels"][:n]-d["ref"][:n, None])**2, axis=-1)**.5
    t = np.array([[r[f"{k}_ms"] for k in ("early", "G0", "fork")] for r in rows])
    choice = np.array([[r[k] for k in ("early", "G0", "fork")] for r in rows])
    assert (np.diff(t, axis=1) >= 0.).all()
    ready = (t <= 1.).sum(1)
    selected = choice[np.arange(n), np.maximum(ready-1, 0)]
    ok = ready > 0
    conditional = j[np.arange(n)[ok], selected[ok]]
    shared = dict(parents=n//8, histories=n, early_only=int((ready == 1).sum()),
                  full_G0=int((ready == 2).sum()), timely_fork=int((ready == 3).sum()),
                  no_output=int((~ok).sum()), accepted=int(ok.sum()),
                  accepted_tracking_mrad=conditional.mean() if ok.any() else "NA",
                  total_tracking_mrad=conditional.mean() if ok.all() else "NA",
                  max_q_mrad=max(r["max_q_mrad"] for r in rows),
                  flips=sum(r["fork"] != r["fp32"] for r in rows))
    result = []
    for k in ("early_ms", "G0_ms", "tape_ms", "ort_ms", "fork_ms", "backlog"):
        values = np.array([r[k] for r in rows])
        tag = k.removesuffix("_ms")
        metric = j[np.arange(n), [r[tag] for r in rows]].mean() if tag in ("early","G0","fork") else "NA"
        result.append(dict(stage=k, **distribution(values), over1=int((values>1.).sum()),
                           over17=int((values>17.).sum()), no_deadline_mrad=metric, **shared))
    return result


def main(args):
    if os.getenv("AS_THREADS") != "1":
        raise ValueError("set AS_THREADS=1 for sequential CPU replay")
    receipt, path, cases = load_pack(args.pack)
    if not receipt["scope"].startswith("fork_") or len(cases["cost"]) != 1024:
        raise ValueError("expected trained 128-parent fork pack")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    raw = load("validation")
    config = dict(model=receipt["model_sha256"], cases=receipt["cases_sha256"],
                  data=file_sha(WORK/"validation.npz"), code=file_sha(Path(__file__)),
                  parents=args.parents, numpy=np.__version__)
    job = dict(config=digest(encode(config)), status="running")
    with heartbeat(out, job):
        engine = Ort(path, receipt, cases)
        for _ in range(3):
            timed(0, raw, cases, engine)
        rows = []
        for start_at in range(0, args.parents*8, 32):
            dest = out / f"part_{start_at:04d}.json"
            done = dest.with_suffix(".done")
            if done.exists():
                if not args.resume or json.loads(done.read_bytes()) != dict(
                        config=job["config"], index=start_at, output=file_sha(dest), exit=0):
                    raise ValueError("invalid partial replay")
            else:
                part = [timed(i, raw, cases, engine) for i in range(start_at, start_at+32)]
                atomic(dest, encode(part))
                atomic(done, encode(dict(config=job["config"], index=start_at,
                                          output=file_sha(dest), exit=0)))
            rows.extend(json.loads(dest.read_bytes()))
            job["last_checkpoint"] = dest.name
            print("timed", len(rows), "histories", flush=True)
        assert [r["index"] for r in rows] == list(range(args.parents*8))
        lock = digest(encode(rows))
        atomic(out / "choices.lock.json", encode(dict(inputs=config, prediction=lock)))
        data = csv_bytes(score(rows))
        atomic(out / "p11_control_pipeline.csv", data)
        atomic(out / "summary.json", encode(dict(job, exit=0, status="done",
                                                prediction=lock, output=digest(data))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--parents", type=int, default=128, choices=(4,128))
    cli.add_argument("--resume", action="store_true")
    main(cli.parse_args())
