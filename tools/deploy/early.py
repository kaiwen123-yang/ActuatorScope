"""AS-P11S. Four CPU workers for physical propagation, strict early cutoffs.

Alternative timing policies share prefix updates, never each other's
choices. This is development replay, with all outputs in volatile memory.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np

from pipeline import (H, WORK, load, load_pack, Ort, norm, history, start, refine, simulate,
                      inputs, timed, update, CANDIDATES, file_sha, atomic, digest, encode,
                      csv_bytes, heartbeat, distribution)
from p11_family import design, menus

LEADS = (17, 12, 5)
STAGES = ("light", "fit", "fork")


def projected(prefix):
    """Only an actually issued prefix is accepted. Do not read future commands."""
    k = prefix.shape[1]
    if k not in (H-lead+1 for lead in LEADS):
        raise ValueError("use the stated cutoff")
    h = np.repeat(prefix[:, -1:], H, axis=1)
    h[:, :k] = prefix
    h[:, k:, 2] = 0.
    h[:, k:, 3] += np.arange(1, H-k+1) * .001
    h[:, k:, 4] = 1.
    return h


def proposals(h, plan, gain, ref, rotation):
    if rotation is None:
        return plan, gain
    # The only T4 metadata exposed is the preselected order of the pulse
    # directions. Rebuild the entire menu using only visible prior readings.
    r = np.r_[h[0, 0, 0], ref]
    a, g = menus(r, 4, np.repeat(h, 8, axis=0), 0., rotation)
    return a[0], g[0]


def issue(prefix, previous, memory, errors, rotation, menu, ref, engine, backlog):
    now = time.perf_counter_ns
    begin = now()
    s = prefix.shape[1]-1
    window = H-s
    state = update(prefix, previous, memory, errors, s)
    done = now()
    h = projected(prefix)
    plan, gain = proposals(h, *menu, ref, rotation)
    # Score only the prefix. Held slots make no additional contribution.
    idx = np.argsort(norm(errors[:, :s+1]), kind="stable")[:4]
    p = CANDIDATES[idx]
    q = deque(maxlen=3)
    z = simulate(state[idx[:1]], p[:1], h[:, None, s+1:, 0])[1][:, 0]
    light = simulate(z, p[:1], plan[None], gain[None])[0][0]
    q.append(int(np.mean((light-ref)**2, -1).argmin()))
    first = now()
    p[:1] = refine(h, p[:1])
    z = history(h, p[:1])[0]
    fit = simulate(z, p[:1], plan[None], gain[None])[0][0]
    q.append(int(np.mean((fit-ref)**2, -1).argmin()))
    second = now()
    x = inputs(p, h, plan, gain, ref)
    third = now()
    y = engine(x)
    if not np.isfinite(y["cost"]).all():
        raise FloatingPointError("invalid raw choice")
    q.append(int(np.argmin(y["cost"])))
    end = now()
    elapsed = [backlog + (v-begin)*1.e-6 for v in (first, second, end)]
    record = dict(window=window, backlog=backlog, tape=(third-second)*1.e-6,
                  head=(end-third)*1.e-6, actions=list(q), elapsed=elapsed)
    return record, state, (done-begin)*1.e-6, plan, gain


def replay(i, raw, rotations, engine, pack):
    # Direct 4-worker replay uses the same serial ordering as AS-P11R.
    immediate = timed(i, raw, pack, engine)
    direct = dict(window=1, backlog=immediate["backlog"], tape=immediate["tape_ms"],
                  head=immediate["ort_ms"], actions=[immediate[k] for k in ("early", "G0", "fork")],
                  elapsed=[immediate[k] for k in ("early_ms", "G0_ms", "fork_ms")])
    records = [direct]
    # Fresh state for the early alternatives. No direct-replay output or
    # post-cut observations enter issue(). T1--3 plans are pre-scheduled.
    rx = raw["rx"][i:i+1]
    rotation = rotations[i//8]
    menu = (raw["plan"][i], raw["gain"][i]) if rotation is None else (None, None)
    state = start(np.full((len(CANDIDATES), 1), rx[0, 0, 0]))
    memory = np.zeros((len(state), H, 2))
    errors = np.zeros_like(memory)
    finish = 0.
    for t in range(H-min(LEADS)+1):
        if H-t in LEADS:
            # The late bytes are outside the passed array. Supply a separate
            # copy to prevent even a view of the withheld suffix.
            prefix = rx[:, :t+1].copy()
            row, state, spent, a, g = issue(prefix, state, memory, errors, rotation,
                                             menu, raw["ref"][i], engine, max(0., finish-t))
            np.testing.assert_array_equal(a, raw["plan"][i])
            np.testing.assert_array_equal(g, raw["gain"][i])
            records.append(row)
        else:
            begin = time.perf_counter_ns()
            state = update(rx, state, memory, errors, t)
            spent = (time.perf_counter_ns()-begin)*1.e-6
        # Each window represents a different control loop. Charge only
        # earlier packet processing, not the other alternative solves.
        finish = max(finish, t)+spent
    return dict(index=i, records=records)


def verify_cut(raw, rotations):
    for i in range(32):
        for lead in LEADS:
            k = H-lead+1
            h = raw["rx"][i:i+1].copy()
            h[:, k:] = np.nan
            pred = projected(h[:, :k])
            assert np.isfinite(pred).all() and (pred[:, k:, 4] == 1.).all()
            np.testing.assert_array_equal(pred[:, k:, 0], np.repeat(h[:, k-1:k, 0], H-k, 1))
            if rotations[i//8] is not None:
                # In the frozen T4 design, the last *nonzero* correction
                # only reads slot 40+136. Poison every later angle.
                pred[:, 177:, 1] = 1.e6
                a, g = proposals(pred, None, None, raw["ref"][i], rotations[i//8])
                np.testing.assert_array_equal(a, raw["plan"][i])
                np.testing.assert_array_equal(g, raw["gain"][i])


def summary(records):
    d = load("validation", private=True)
    n = len(records)
    idx = np.arange(n)
    j = 1000*np.mean((d["labels"][:n]-d["ref"][:n, None])**2, -1)**.5
    ref = np.array([row["records"][0]["actions"][-1] for row in records])
    draws = np.random.default_rng(111217).integers(n//8, size=(10000, n//8))
    report = []
    for lead in (1, *LEADS):
        items = [next(u for u in row["records"] if u["window"] == lead) for row in records]
        elapsed = np.array([u["elapsed"] for u in items])
        actions = np.array([u["actions"] for u in items])
        assert np.all(np.diff(elapsed, axis=1) >= 0.)
        available = (elapsed <= lead).sum(1)
        choice = actions[idx, np.maximum(0, available-1)]
        ok = available > 0
        # Post-score only. The timing procedure never accessed these suffixes.
        k = H-lead+1
        mismatch = np.any(d["rx"][:n, k:, 0] != d["rx"][:n, k-1:k, 0], axis=1)
        for m, stage in enumerate((*STAGES, "selected")):
            if stage == "selected":
                use, output = ok, choice
                time_ms = elapsed[idx, np.maximum(0, available-1)][ok]
                timely = int(ok.sum())
            else:
                use, output = np.ones(n, bool), actions[:, m]
                time_ms = elapsed[:, m]
                timely = int((time_ms <= lead).sum())
            metrics = j[idx[use], output[use]]
            if use.all():
                delta = (metrics-j[idx, ref]).reshape(-1, 8).mean(1)
                lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
                diff = delta.mean()
                total = metrics.mean()
            else:
                lo = hi = diff = total = "NA"
            quantiles = distribution(time_ms) if len(time_ms) else {
                k: "NA" for k in ("p50","p95","p99","p999","max")}
            report.append(dict(lead=lead, stage=stage, parents=n//8, histories=n,
                               **quantiles, ready=timely, light_used=int((available == 1).sum()),
                               fit_used=int((available == 2).sum()), fork_used=int((available == 3).sum()),
                               no_output=int((~ok).sum()), command_mismatch=int(mismatch.sum()),
                               action_changes=int((output[use] != ref[use]).sum()),
                               scored=int(use.sum()), scored_mrad=metrics.mean() if len(metrics) else "NA",
                               full_mrad=total, delta_fork=diff, lo=lo, hi=hi,
                               over17=int((time_ms > 17.).sum())))
    return report


def run(args):
    if os.getenv("AS_THREADS") != "4":
        raise ValueError("use AS_THREADS=4; ORT remains single-threaded")
    raw = load("validation")
    info, path, cases = load_pack(args.pack)
    if not info["scope"].startswith("fork_5101_20000") or len(cases["cost"]) != 1024:
        raise ValueError("use the full validation decision pack")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(model=info["model_sha256"], cases=info["cases_sha256"], numpy=np.__version__,
                     parents=args.parents, validation=file_sha(WORK/"validation.npz"),
                     code={file: file_sha(Path(__file__).with_name(file)) for file in
                           ("pipeline.py", "early.py", "stream_family.py", "nx_replay.py")})
    state = dict(config=digest(encode(signature)), status="running")
    with heartbeat(out, state):
        # Only the random direction order from the task designer is needed
        # by the T4 scheduler. Physical states and parameters are discarded.
        rotations = [int(design(i)[-1]) if i%4 == 3 else None for i in range(512,512+args.parents)]
        verify_cut(raw, rotations)
        engine = Ort(path, info, cases)
        for _ in range(3):
            replay(0, raw, rotations, engine, cases)
        rows = []
        for offset in range(0, args.parents*8, 32):
            part = out / f"part_{offset:04d}.json"
            done = part.with_suffix(".done")
            if done.exists():
                if not args.resume or json.loads(done.read_bytes()) != dict(
                        config=state["config"], offset=offset, output=file_sha(part), exit=0):
                    raise ValueError("incompatible early replay")
            else:
                batch = [replay(i, raw, rotations, engine, cases) for i in range(offset, offset+32)]
                atomic(part, encode(batch))
                atomic(done, encode(dict(config=state["config"], offset=offset,
                                         output=file_sha(part), exit=0)))
            rows.extend(json.loads(part.read_bytes()))
            state["last_checkpoint"] = offset
            print("checked", len(rows), "histories", flush=True)
        assert [r["index"] for r in rows] == list(range(args.parents*8))
        lock = digest(encode(rows))
        atomic(out / "choices.lock.json", encode(dict(inputs=signature, prediction=lock)))
        data = csv_bytes(summary(rows))
        atomic(out / "p11_control_early.csv", data)
        atomic(out / "summary.json", encode(dict(state, status="done", exit=0,
                                                output=digest(data), prediction=lock)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--parents", type=int, default=128, choices=(4,128))
    cli.add_argument("--resume", action="store_true")
    run(cli.parse_args())
