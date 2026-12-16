"""Offline L5 development study. NumPy and optionally Numba. See p11_control.md."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from threading import Event, Thread

import numpy as np

from replay import suite, episode, self_test
from servo import CYCLES, PRE, STEP, END, ROUNDS, parent

HERE = Path(__file__).resolve().parent
BLOCK = 8


def digest(b):
    return hashlib.sha256(b).hexdigest()


def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "NA"


def recipe(ids):
    raw = hashlib.sha256()
    for i in ids:
        for arr in parent(i):
            raw.update(arr.tobytes())
    return dict(schema=1, source={p: digest((HERE / p).read_text(encoding="utf8").encode())
                                 for p in ("servo.py", "replay.py", "study.py")},
                python=platform.python_version(), numpy=np.__version__, numba=version("numba"),
                jit_disabled=os.getenv("NUMBA_DISABLE_JIT", "0"),
                input_sha256=raw.hexdigest(), parent_ids=list(ids),
                policies=[p.__dict__ for p in suite()], hardware_feedback=False)


def encode(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, default=np.generic.item) + "\n").encode()


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return buf.getvalue().encode()


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


@contextmanager
def heartbeat(out, info):
    event = Event()
    lock = out / "active.lock"
    with lock.open("x", encoding="utf8") as f:
        f.write(str(os.getpid()))

    def update():
        while True:
            atomic(out / ".heartbeat", encode(dict(info, timestamp_ns=time.time_ns())))
            if event.wait(5):
                return

    thread = Thread(target=update, daemon=True)
    thread.start()
    try:
        yield
    finally:
        event.set()
        thread.join()
        lock.unlink()


def longest(values):
    run, high = 0, 0
    for value in values:
        run = run + 1 if value else 0
        high = max(high, run)
    return high


def cumulative(i, p, outcome, t):
    assert len(t) == CYCLES and t[-1]["issue"] + STEP == END
    assert all(u["cut"] < u["issue"] and u["source"] <= u["cut"] for u in t)
    status = [u["reason"] for u in t]
    late = [s == "late" for s in status]
    assert set(status) <= {"ok", "stale", "invalid", "basic", "late"}
    return dict(policy=p.name, group=("law_shift" if i % 2 else "in_bank8"), **outcome,
                decisions=len(t), ok=status.count("ok"), basic=status.count("basic"),
                rejected=len(t)-status.count("ok")-status.count("basic"),
                late=sum(late), longest_late=longest(late), first_late=int(late[0]),
                stale=status.count("stale"), invalid=status.count("invalid"),
                changed=sum(u["proposal"] != u["applied"] for u in t),
                mean_age=np.mean([u["age"] for u in t]),
                **{k: sum(u[k] for u in t)
                   for k in ("solves", "kernel_mae_sum", "screen_miss", "fast_flip", "screen_gap_sum")})


def run_chunk(directory, settings, p, block, resume):
    key = f"{p.name}_{block[0]:03d}"
    marker = directory / (key + ".done")
    names = [key + ext for ext in (".json", "_trace.csv")]
    fingerprint = digest(encode([settings, p.__dict__, list(block)]))
    if marker.exists():
        receipt = json.loads(marker.read_bytes())
        if not resume or receipt.get("input") != fingerprint or receipt.get("exit") != 0:
            raise ValueError(f"unmatched or previously completed {key}, use a fresh directory")
        if receipt["outputs"] != {n: digest((directory / n).read_bytes()) for n in names}:
            raise ValueError(f"invalid output for {key}")
        rows = json.loads((directory / names[0]).read_bytes())
        if [r["parent"] for r in rows] != list(block):
            raise ValueError("wrong parents")
        return rows
    rows = []
    ticks = []
    for i in block:
        result, t, stages = episode(i, p, trace=True, audit=True, verify=(i < 2))
        rows.append(cumulative(i, p, result, t))
        for sample, costs in zip(t, stages):
            ticks.append(dict(policy=p.name, **sample,
                              **dict(zip(("cache_ns", "features_ns", "solve_ns", "queue_ns"), costs))))
    files = [encode(rows), csv_bytes(ticks)]
    for name, payload in zip(names, files):
        atomic(directory / name, payload)
    atomic(marker, encode(dict(input=fingerprint, exit=0, count=len(rows),
                               outputs={n: digest(b) for n, b in zip(names, files)})))
    return rows


def report(rows, n):
    by_name = {}
    for r in rows:
        by_name.setdefault(r["policy"], []).append(r)
    for p in suite():
        block = by_name[p.name]
        assert [r["parent"] for r in block] == list(range(n))
    for a, b in (("batch_1", "menu_7x4"), ("batch_1_fault", "menu_7x4_fault"),
                 ("no_update", "repeat_no_data")):
        for x, y in zip(by_name[a], by_name[b]):
            assert x["rmse"] == y["rmse"] and x["tv"] == y["tv"]
    rng = np.random.default_rng(111217)
    summary = []
    for group in ("all", "in_bank8", "law_shift"):
        filtered = {k: [r for r in v if group == "all" or r["group"] == group]
                    for k, v in by_name.items()}
        count = len(filtered["basic"])
        draws = rng.integers(count, size=(10_000, count))

        def error(k):
            return np.array([r["rmse"] for r in filtered[k]])

        for key, block in filtered.items():
            def total(k):
                return sum(r[k] for r in block)
            metric = error(key)
            comparisons = {}
            for baseline, tag in (("basic", "basic"), ("menu_7x4", "fixed"),
                                  ("cem_full", "cem"), (key.removesuffix("_fault"), "clean")):
                delta = metric - error(baseline)
                low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                comparisons.update({f"d_{tag}": delta.mean(), f"lo_{tag}": low,
                                    f"hi_{tag}": high, f"better_{tag}": int((delta < -1e-9).sum())})
            rounds = total("solves") * ROUNDS if key.startswith("cem_screen") else 0
            summary.append(dict(policy=key, group=group, parents=count, rmse=metric.mean(),
                                peak=total("peak")/count, end_rms=total("end_rms")/count,
                                tv=total("tv")/count, **comparisons,
                                **{k: total(k) for k in
                                   ("decisions", "ok", "basic", "rejected", "late",
                                    "first_late", "stale", "invalid", "changed", "solves")},
                                max_consecutive=max(r["longest_late"] for r in block),
                                mean_age=total("mean_age")/count, audit_rounds=rounds,
                                kernel_mae=total("kernel_mae_sum")/rounds if rounds else "NA",
                                screen_miss=total("screen_miss") if rounds else "NA",
                                fast_flip=total("fast_flip") if rounds else "NA",
                                gap=total("screen_gap_sum")/rounds if rounds else "NA"))
    return summary


def validate(directory):
    with (directory / "p11_control_parents.csv").open(encoding="utf8") as f:
        entries = list(csv.DictReader(f))
    data = []
    for row in entries:
        data.append({k: v if k in ("policy", "group") else float(v) for k, v in row.items()})
    actual = report(data, int(max(r["parent"] for r in data)) + 1)
    with (directory / "p11_control.csv").open(encoding="utf8") as f:
        published = list(csv.DictReader(f))
    assert len(actual) == len(published)
    for a, b in zip(actual, published):
        assert set(a) == set(b)
        for k, v in a.items():
            if isinstance(v, str):
                assert b[k] == v
            else:
                np.testing.assert_allclose(v, float(b[k]), atol=5.e-9, rtol=5.e-10, err_msg=k)
    print(f"PASS {len(data)} parent rows, {len(actual)} paired summary rows, 10,000 draws.")


def run(out, n, resume):
    if n < 2 or n > 128 or n % 2:
        raise ValueError("choose an even number of development parents, <= 128")
    out.mkdir(parents=True, exist_ok=True)
    settings = recipe(range(n))
    chunks = out / "chunks"
    chunks.mkdir(exist_ok=True)
    job = dict(config_sha=digest(encode(settings)), status="running", last_checkpoint=None,
               resume_command=" ".join(sys.argv + ([] if resume else ["--resume"])))
    with heartbeat(out, job):
        manifest = out / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_bytes()) != settings:
            raise ValueError("run inputs changed, choose a new directory")
        atomic(manifest, encode(settings))
        self_test()
        records = []
        for p in suite():
            start = time.monotonic()
            for i in range(0, n, BLOCK):
                block = range(i, min(i+BLOCK, n))
                records.extend(run_chunk(chunks, settings, p, block, resume))
                job["last_checkpoint"] = f"{p.name}_{i:03d}"
            print(p.name, len(records), "cumulative episodes", round(time.monotonic()-start, 2), "s",
                  flush=True)
        summary = report(records, n)
        files = {"p11_control.csv": csv_bytes(summary), "p11_control_parents.csv": csv_bytes(records)}
        for name, b in files.items():
            atomic(out / name, b)
        validate(out)
        job.update(status="passed", outputs={k: digest(v) for k, v in files.items()},
                   episodes=len(records), exit=0)
        atomic(out / "summary.json", encode(job))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parents", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()
    if opts.out:
        run(opts.out, opts.parents, opts.resume)
    else:
        validate(HERE.parents[1] / "results")
