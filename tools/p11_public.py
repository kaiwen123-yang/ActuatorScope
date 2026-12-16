"""AS-P11P. Rebuild development-only public panels with external, verified inputs."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from public11 import panel, records
from public11.records import require

CORE = "emps ced xl330 sts pace ur5 omx so101 franka kr300".split()
ROOT = Path(__file__).resolve().parents[1]


def dataset(name, args):
    if name in ("omx", "so101", "franka"):
        return records.nad(args.na, name)
    if name in ("xl330", "sts"):
        return records.bam(args.raw, name)
    return getattr(records, name)(args.raw)


def write(path, items):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(items[0]), lineterminator="\n")
        out.writeheader()
        for row in items:
            out.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                          for k, v in row.items()})
    tmp.replace(path)


def read(path):
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def verify(out):
    details = read(out / "p11_public_scores.csv")
    checks = read(out / "p11_public_summary.csv")
    audit = read(out / "p11_public_inputs.csv")
    records = {(r["dataset"], r["record"]): r for r in audit}
    require(len(audit) == len(records), "duplicate inputs")
    for r in details:
        require(int(r["cuts"]) == int(records[r["dataset"], r["record"]]["cuts"]), "cut counts")
        for k in ("rmse", "end", "p95"):
            r[k] = float(r[k])
            require(np.isfinite(r[k]) and r[k] >= 0, "score range")
        r["cuts"] = int(r["cuts"])
    for a, b in zip(panel.summarize(details), checks, strict=True):
        for k, v in a.items():
            if k in ("rmse", "end", "p95"):
                np.testing.assert_allclose(v, float(b[k]), rtol=1e-8, atol=1e-10)
            else:
                require(str(v) == b[k], k)
    print("verified", len(audit), "series", len(details), "scores", len(checks), "summaries")


def verify_complete(out):
    from collections import Counter, defaultdict
    source = read(out / "p11_public_inputs.csv")
    expected = dict(emps=2, ced=4, xl330=358, sts=100, pace=15, ur5=18,
                    omx=306, so101=90, franka=30, kr300=72)
    require(Counter(r["dataset"] for r in source) == expected, "incomplete inventory")
    info = {(r["dataset"], r["record"]): r for r in source}
    train, test = defaultdict(set), defaultdict(set)
    for r in read(out / "p11_public_splits.csv"):
        idx = r["dataset"], r["split"]
        target = train if r["role"] == "train" else test
        require((r["dataset"], r["record"]) in info and r["record"] not in target[idx], "split key")
        target[idx].add(r["record"])
    for idx in train:
        require(train[idx].isdisjoint(test[idx]) and train[idx] and test[idx], "split overlap")
        def digests(keys):
            return {info[idx[0], key]["sha256"] for key in keys}
        require(digests(train[idx]).isdisjoint(digests(test[idx])), "duplicate file")
    scores = read(out / "p11_public_scores.csv")
    methods = defaultdict(set)
    for r in scores:
        idx = r["dataset"], r["split"]
        require(r["record"] in test[idx], "score outside evaluation panel")
        require(int(r["train_records"]) == len(train[idx]), "training count")
        key = idx, r["access"], r["method"], int(r["seed"])
        methods[key].add(r["record"])
    require(all(group == test[key[0]] for key, group in methods.items()), "dropped evaluation case")
    logs = read(out / "p11_public_train.csv")
    for idx in train:
        for method in ("mlp", "gru", "transformer"):
            for seed in (5101, 5102, 5103):
                require((idx, "history", method, seed) in methods, "missing seed")
        for method in ("hold", "cv", "diff", "full", "full_rls"):
            require((idx, "history", method, 0) in methods, "missing history baseline")
    require(len(logs) == 9*len(train) and all(int(r["steps"]) == 1000 for r in logs), "training budget")
    require(len(train) == 24, "missing protocol")
    for suffix, count in (("emps", 8), ("unitraj", 342), ("ur10_plan", 11),
                          ("ur10_rtde", 36), ("repeat", 36), ("ros", 30)):
        require(len(read(out / f"p11_public_{suffix}.csv")) == count, "missing " + suffix)
    ros = read(out / "p11_public_ros.csv")
    for r in ros:
        for side in ("real", "sim"):
            require(int(r["pairs"])+int(r[side+"_unmatched"]) == int(r[side]), "ROS support")
    print("verified", len(train), "splits", len(logs), "neural scores",
          len({r["config"] for r in logs}), "distinct fits and six special tables")


def run(args):
    if args.neural:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        from public11 import learn
        learn.torch.set_num_threads(1)
        learn.torch.use_deterministic_algorithms(True)
        if args.device == "cuda":
            learn.torch.cuda.set_per_process_memory_fraction(.05)
    audit, scores, train_log, splits = [], [], [], []
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        print("load", name, flush=True)
        rows = [panel.make(r) for r in dataset(name, args)]
        require(len(rows) == len(set(r.key for r in rows)) > 0, "record identity")
        require(len(rows) == len(set(r.audit["sha256"] for r in rows)), "duplicate raw record")
        for r in rows:
            audit.append(dict(dataset=name, **r.audit, meta=json.dumps(r.meta, sort_keys=True)))
        for split, train, test in panel.partitions(name, rows):
            require(train and test and not {r.key for r in train} & {r.key for r in test},
                    "empty or overlapping split")
            shared = {r.audit["input_sha256"] for r in train}
            for role, group in (("train", train), ("evaluate", test)):
                for r in group:
                    splits.append(dict(dataset=name, split=split, record=r.key, role=role,
                                       repeat_train_input=int(r.audit["input_sha256"] in shared)
                                       if role == "evaluate" else ""))
            print(name, split, len(train), len(test), sum(len(r.seq) for r in test), flush=True)
            for mode, model, p in panel.baselines(name, train, test):
                scores.extend(panel.score(name, split, train, test, mode, model, p))
            if args.neural:
                for method in learn.MODELS:
                    for seed in learn.SEEDS:
                        pred, metadata = learn.fit(train, test, method, seed, args.steps, args.device,
                                                   args.work, args.resume)
                        train_log.append(dict(dataset=name, split=split, **metadata))
                        scores.extend(panel.score(name, split, train, test, "history", method, pred, seed))
                        print(method, seed, metadata["config"][:12], round(metadata["seconds"], 3),
                              flush=True)
            pulse = dict(dataset=name, split=split, time=time.time(), score_rows=len(scores))
            (args.work / "progress.json").write_text(json.dumps(pulse), encoding="utf-8")
    tables = dict(inputs=audit, scores=scores, summary=list(panel.summarize(scores)), splits=splits)
    if train_log:
        tables["train"] = train_log
    hashes = {}
    for name, items in tables.items():
        path = args.out / f"p11_public_{name}.csv"
        write(path, items)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    verify(args.out)
    done = dict(args=sys.argv, tables=hashes, exit=0, finished=time.time())
    (args.work / "done.json").write_text(json.dumps(done), encoding="utf-8")


def special(args):
    from public11 import special as tests
    args.out.mkdir(parents=True, exist_ok=True)
    for job in args.special:
        if job == "ur10":
            values = list(tests.ur10(args.raw))
            for label in ("plan", "rtde"):
                rows = [r for k, r in values if k == label]
                write(args.out / f"p11_public_ur10_{label}.csv", rows)
                print("UR10e", label, len(rows))
        else:
            procedure = {"emps": tests.emps_physics, "unitraj": tests.unitraj,
                         "ros": tests.ros, "repeat": tests.repeated}[job]
            rows = list(procedure(args.raw))
            write(args.out / f"p11_public_{job}.csv", rows)
            print(job, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--na", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--datasets", nargs="+", default=CORE, choices=CORE)
    parser.add_argument("--special", nargs="+", choices=("emps", "ur10", "unitraj", "ros", "repeat"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    if args.special:
        if args.raw is None or args.out is None:
            parser.error("special panels require --raw and --out")
        special(args)
    elif args.raw is None:
        verify(args.out or ROOT / "results")
        if args.out is None:
            verify_complete(ROOT / "results")
    else:
        if args.work is None or args.out is None or args.steps < 1:
            parser.error("rebuild requires --work, --out and positive step count")
        run(args)
