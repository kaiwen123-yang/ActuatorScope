"""AS-008NA. Audit upstream OpenManipulator-X payload evaluation and its denominators.

Use a trusted external installation. No weights, raw CSVs or rollouts are published.
The official evaluator itself performs inference. This script re-scores its dumps.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "local" / "omx"
CONFIG = "configs/weight_all.yaml"
EVAL = "evaluate_actuator.py"
# Sorted release paths and Git blob IDs, 541a93aac4368e73883e86a51f31a7add6bde059.
INPUTS = "dc67f09e309cf52303b567aa3979475553e792c7e3a2223f4e9ba6928a9b57b4"
EMA = "e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b"
RAW = "851befafe0b33e330914eb6c1ad98a8bf26cab75778d7afc4a76ef2c725e12f3"
WINDOWS = [10, 100, 200, 300, 400, 500, 600, "full"]
METRICS = ["J1", "J2", "J3", "J4", "J5", "Force", "ForceZ"]
COLUMNS = ["J1_deg", "J2_deg", "J3_deg", "J4_deg", "grip_mm", "xyz_N", "z_N"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_inputs(src, ema, raw):
    for path, digest in [(ema, EMA), (raw, RAW)]:
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path.name)
    cfg = yaml.safe_load((src / CONFIG).read_text(encoding="utf-8"))
    train = set(cfg["datasets"])
    val = set(cfg["val_datasets"])
    test = cfg["test_datasets"]
    check(len(train) == 72 and len(val) == len(test) == 9, "split sizes")
    check(set(cfg["train_eval_datasets"].values()) <= train, "train diagnostics")
    files = train | val | set(test.values())
    check(len(files) == 90, "duplicated path across splits")
    files.update([CONFIG, EVAL])
    for pattern in ["models/*.py", "robot/*.xml", "robot/LICENSE", "robot/assets/*.stl"]:
        files.update(p.relative_to(src).as_posix() for p in src.glob(pattern))
    hashes = {}
    for file in sorted(files):
        data = (src / file).read_bytes()
        hashes[file] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    index = "".join(f"{f} {h}\n" for f, h in hashes.items()).encode()
    check(len(hashes) == len(set(hashes.values())) == 110, "input count or duplicate blob")
    check(hashlib.sha256(index).hexdigest() == INPUTS, "release differs")
    print("110 release files and both checkpoint digests match")
    return test


def evaluate(src, checkpoint, folder, use_field):
    folder.mkdir(parents=True, exist_ok=True)
    config = src / CONFIG
    if use_field:
        config = folder / "weight_all.yaml"
        config.write_bytes((src / CONFIG).read_bytes() + b"\nuse_ema_params: true\n")
    command = [sys.executable, "-B", "-u", EVAL, "--config", str(config),
               "--model_path", str(checkpoint), "--output", str(folder / "weight_all_eval.json"),
               "--dump_rollout", str(folder / "rollouts")]
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               XDG_CACHE_HOME=str(RUNS / ".cache"))
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def score_task(src, file, folder, task, report):
    # Rebuild official targets from input CSVs, independently of the JSON and npz labels.
    with (src / file).open(encoding="utf-8-sig", newline="") as f:
        samples = list(csv.DictReader(f))
    clock = np.array([float(row["timestamp"]) for row in samples])
    check(np.all(np.diff(clock) > 0), "nonmonotonic time")
    q = np.array([[float(row[f"pos{i}"]) for i in range(1, 5)] +
                  [float(row["aperture"]) / 1000] for row in samples[1:]])
    force = np.array([[float(row[f"force_{i}"]) for i in "xyz"] for row in samples[:-1]])
    tagged = force[:, 2] != -999
    check((force[:, :2] == -999).all(), "unexpected X or Y label")
    force[force == -999] = 0
    steps = len(q)
    check(report["n_steps"] == steps and steps >= 600, task)
    with np.load(folder / "rollouts" / f"{task}_rollout.npz", allow_pickle=False) as data:
        sim, pred = data["sim_q"], data["force_pred"]
        np.testing.assert_allclose(data["gt_q"][:, [0, 1, 2, 3, 5]], q, atol=1e-12, rtol=0)
        np.testing.assert_allclose(data["force_gt"], force, atol=1e-6, rtol=0)
    check(sim.shape == q.shape and pred.shape == force.shape, "trajectory shape")
    error = abs(sim - q) * np.array([180 / np.pi] * 4 + [1000])
    force_error = abs(pred - force)
    for window in WINDOWS:
        n = steps if window == "full" else window
        suffix = "" if window == "full" else f"@{window}"
        expected = np.array([report[k + suffix] for k in METRICS])
        check(np.isfinite(expected).all() and report["J6" + suffix] == expected[4], task)
        values = [*error[:n].mean(0), force_error[:n].mean(), force_error[:n, 2].mean()]
        np.testing.assert_allclose(values, expected, atol=1e-6, rtol=0, equal_nan=False)
        elapsed_ms = round(float(clock[n] - clock[0]) * 1000, 3)
        yield window, n, int(tagged[:n].sum()), elapsed_ms, expected


def score(src, tasks, variant, folder):
    output = json.loads((folder / "weight_all_eval.json").read_text(encoding="utf-8"))
    check(set(output) == set(tasks) | {"AVERAGE"}, "missing or unexpected task")
    log = (folder / "run.log").read_text(encoding="utf-8")
    check(("Using EMA parameters" in log) == (variant == "ema_field"), "wrong field")
    file_name = "omx_weight_all.pkl" if variant == "raw_file_default" else "omx_weight_all_ema.pkl"
    check(file_name in log and "Checkpoint carries feature normalization" in log, "run log")
    if variant == "ema_field":
        expected = (src / CONFIG).read_bytes() + b"\nuse_ema_params: true\n"
        check((folder / "weight_all.yaml").read_bytes() == expected, "modified config")
    rows, means = [], []
    for name, file in tasks.items():
        for window, n, tags, ms, values in score_task(src, file, folder, name, output[name]):
            rows.append([variant, name, window, n, tags, 17 * n, ms, *values])
    for group, names in [("all9", set(tasks)), ("loaded7", {k for k in tasks if k.endswith("g")})]:
        check(len(names) == (9 if group == "all9" else 7), group)
        for window in WINDOWS:
            block = [r for r in rows if r[1] in names and r[2] == window]
            steps, tagged = sum(r[3] for r in block), sum(r[4] for r in block)
            mean = np.mean([r[-7:] for r in block], axis=0)
            if group == "all9":
                suffix = "" if window == "full" else f"@{window}"
                ref = [output["AVERAGE"][k + suffix] for k in METRICS[:5]]
                np.testing.assert_allclose(mean[:5], ref, atol=1e-12, rtol=0)
                if window == "full":
                    check((steps, tagged) == (7239, 3914), "unexpected sample counts")
                    print(variant, "full MAE", mean[:5])
            means.append([variant, group, window, len(names), steps, tagged, *mean])
    return rows, means


def save_or_compare(name, header, rows, write):
    path = ROOT / "results" / f"omx_{name}.csv"
    if write:
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([header, *rows])
    with path.open(encoding="utf-8", newline="") as f:
        headings, *saved = csv.reader(f)
    check(headings == header and len(rows) == len(saved), name)
    for row, reference in zip(rows, saved):
        check(list(map(str, row[:-7])) == reference[:-7], name)
        np.testing.assert_allclose(row[-7:], list(map(float, reference[-7:])), atol=1e-6, rtol=0)
    print(path.name, len(rows), "rows checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="External official NeuralActuator directory")
    parser.add_argument("--ema", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--run", action="store_true", help="Run the trusted external evaluator")
    parser.add_argument("--write", action="store_true", help="Replace the two derived CSVs")
    args = parser.parse_args()
    src = args.source.resolve()
    ema = (args.ema or src / "checkpoints/omx_weight_all_ema.pkl").resolve()
    raw = (args.raw or src / "checkpoints/omx_weight_all.pkl").resolve()
    tasks = check_inputs(src, ema, raw)
    per_task, summary = [], []
    for variant, ckpt, folder in [("ema_file_default", ema, RUNS),
                                  ("ema_field", ema, RUNS / "field"),
                                  ("raw_file_default", raw, RUNS / "raw")]:
        if args.run:
            evaluate(src, ckpt, folder, variant == "ema_field")
        rows, means = score(src, tasks, variant, folder)
        per_task.extend(rows)
        summary.extend(means)
    save_or_compare("tasks", ["variant", "task", "window", "steps", "z_tagged",
                             "nominal_ms", "recorded_ms", *COLUMNS],
                    per_task, args.write)
    save_or_compare("summary", ["variant", "group", "window", "tasks", "steps", "z_tagged",
                               *COLUMNS], summary, args.write)


if __name__ == "__main__":
    main()
