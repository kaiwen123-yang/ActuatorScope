"""Benchmark local replay only. Does not sample a bus, device or actuator."""
import argparse
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from replay import suite, episode
from servo import CYCLES
from study import atomic, csv_bytes, digest, encode, heartbeat, longest, recipe

POLICIES = ("menu_3x1", "menu_7x1", "menu_3x4", "menu_7x4", "menu_3x8", "menu_7x8",
            "batch_1", "batch_5", "batch_12", "batch_17", "delay", "cem_full", "cem_screen")
# No real-time clock alignment is attempted. Per-slot observations are
# synthetic and the measured software times are compared to their budgets.
FIELDS = ("stream_ns", "features_ns", "rollout_ns", "queue_ns", "budget_ms", "age_ms",
          "late", "rejected", "solves", "basic", "command", "episode_rmse", "candidate")


def distribution(ns):
    t = np.asarray(ns, float)
    if not len(t):
        raise ValueError("no measurements")
    levels = np.quantile(t, [.5, .95, .99, .999, 1.])
    return dict(zip(("p50", "p95", "p99", "p999", "max"), levels))


def summaries(key, samples):
    flat = samples.reshape(-1, len(FIELDS))
    tags = np.tile(np.arange(CYCLES), len(samples))
    rows = []
    for phase, select in (("all", tags >= 0), ("first", tags == 0), ("later", tags > 0)):
        values = flat[select]
        elapsed = values[:, 1:4].sum(axis=-1) / 1e6
        late = values[:, 6].astype(bool)
        actual = values[:, 8].astype(bool)
        if phase == "first" and key == "delay":
            assert not np.any(actual)
        # No inference occurred on the planned basic cycle or a stale reading.
        p99solve = np.quantile(values[actual, 2] / 1e6, .99) if actual.any() else "NA"
        runs = [longest(x[:, 6]) for x in samples]
        rows.append(dict(policy=key, phase=phase, episodes=len(samples), records=len(values),
                         solves=int(actual.sum()), **distribution(elapsed),
                         jitter_std=np.std(elapsed), p99_inference=p99solve,
                         p99_async=np.quantile(values[:, 0] / 1e6, .99),
                         p99_features=np.quantile(values[:, 1] / 1e6, .99),
                         p99_enqueue=np.quantile(values[:, 3] / 1e6, .99),
                         p99_age=np.quantile(values[:, 5], .99),
                         late=int(late.sum()), rejected=int(values[:, 7].sum()),
                         planned_basic=int(values[:, 9].sum()),
                         over_1ms=int((elapsed > 1.).sum()), over_17ms=int((elapsed > 17.).sum()),
                         consecutive=max(runs) if phase == "all" else "NA",
                         rmse_with_fallback=values[:, 11].mean() if phase == "all" else "NA"))
    return rows


def measure(policy, start, count):
    samples = np.empty((count, CYCLES, len(FIELDS)))
    for j in range(count):
        result, t, stages = episode((start+j) % 128, policy, trace=True, audit=False, realtime=True)
        for k, item in enumerate(t):
            status = item["reason"]
            samples[j, k] = [*stages[k], item["budget"], item["age"], status == "late",
                             status not in ("ok", "basic"), item["solves"], status == "basic",
                             item["applied"], result["rmse"], item["proposal"]]
    assert np.isfinite(samples).all()
    return samples


def run(out, primary, remaining, resume):
    out.mkdir(parents=True, exist_ok=True)
    settings = recipe(range(128))
    settings.update(machine=platform.machine(), board="NA", physical_tx="NA",
                    policy_keys=POLICIES, primary=primary, remaining=remaining, fields=FIELDS,
                    source_host=digest(Path(__file__).read_bytes()), timer="perf_counter_ns",
                    timer_resolution=time.get_clock_info("perf_counter").resolution,
                    threads={k: os.getenv(k, "unknown") for k in
                             ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")})
    config = digest(encode(settings))
    job = dict(config_sha=config, status="running")
    with heartbeat(out, job):
        manifest = out / "manifest.json"
        if manifest.exists() and digest(manifest.read_bytes()) != config:
            raise ValueError("host benchmark changed, use a new directory")
        atomic(manifest, encode(settings))
        rows = []
        for key in POLICIES:
            policy = next(p for p in suite() if p.name == key)
            total = primary if key == "menu_7x4" else remaining
            if total < 1:
                raise ValueError("choose positive counts")
            for k in range(4):
                episode(k, policy, trace=True, audit=False, realtime=True)
            parts = []
            for start in range(0, total, 128):
                n = min(total - start, 128)
                name = f"{key}_{start:05d}"
                path, marker = out / (name + ".npy"), out / (name + ".done")
                if marker.exists():
                    previous = json.loads(marker.read_bytes())
                    if not resume or previous != dict(input=config, output=digest(path.read_bytes()),
                                                       episodes=n, policy=asdict(policy), exit=0):
                        raise ValueError(f"invalid completion {name}")
                else:
                    data = measure(policy, start, n)
                    with path.open("wb") as f:
                        np.save(f, data, allow_pickle=False)
                    atomic(marker, encode(dict(input=config, output=digest(path.read_bytes()),
                                               episodes=n, policy=asdict(policy), exit=0)))
                parts.append(np.load(path, allow_pickle=False))
                job["last_checkpoint"] = name
            stats = summaries(key, np.concatenate(parts))
            print(key, stats[0]["records"], "p99 ms", stats[0]["p99"],
                  "late", stats[0]["late"], flush=True)
            rows.extend(stats)
        report = csv_bytes(rows)
        atomic(out / "p11_control_host.csv", report)
        atomic(out / "summary.json", encode(dict(job, status="passed", output=digest(report),
                                                 rows=len(rows), exit=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--primary", type=int, default=4224,
                        help="episodes for menu_7x4 (33 passes over the 128 development parents)")
    parser.add_argument("--remaining", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    cfg = parser.parse_args()
    run(cfg.out, cfg.primary, cfg.remaining, cfg.resume)
