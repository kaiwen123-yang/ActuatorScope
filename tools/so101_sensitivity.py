"""AS-008NR. Two SO-101 residual diagnostics and the direct checkpoint on CPU and CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from release_panel import CACHE, architecture, output, require, run_eval, splits, verify_source
import numpy as np
import pandas as pd
import yaml

DIRECT = "so101_weight"
RESIDUAL = "so101_weight_residual"
ASSUMPTION = 1.91229675  # Nm per 1,000 signed load counts. Hypothesis only.


def check_scores(src, path, folder, task, ref):
    data = pd.read_csv(src / path)
    data.columns = data.columns.str.strip()
    q = data[[f"pos{i}" for i in range(1, 7)]].to_numpy()[1:]
    force = data[["force_x", "force_y", "force_z"]].to_numpy()[:-1]
    force = np.where(force == -999, 0, force).astype("f")
    require(len(q) == ref["n_steps"], "length")
    with np.load(folder / "dumps" / f"{task}_rollout.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(d["gt_q"], q.astype("f"))
        np.testing.assert_array_equal(d["force_gt"], force)
        # Reproduce native reductions and retain the independent float64 discrepancy.
        native = np.abs(np.rad2deg(d["sim_q"] - q.astype("f")))
        wide = np.abs(np.rad2deg(d["sim_q"].astype(float) - q))
        force_err = np.abs(d["force_pred"] - force)
    drift = 0.
    for stop in [100, 300, 500, None]:
        suffix = f"@{stop}" if stop else ""
        fields = [f"J{i}" for i in range(1, 7)] + ["Force", "ForceZ"]
        expected = [ref[k+suffix] for k in fields]
        values = [*native[:stop].mean(0), force_err[:stop].mean(), force_err[:stop, 2].mean()]
        require(np.isfinite(values).all(), task)
        np.testing.assert_allclose(values, expected, atol=1e-7, rtol=0)
        drift = max(drift, float(np.abs(wide[:stop].mean(0) - expected[:6]).max()))
    return dict(steps=len(q), float64_drift_deg=drift, xyz_N=ref["Force"], z_N=ref["ForceZ"],
                **{f"J{i}_deg": ref[f"J{i}"] for i in range(1, 7)})


def gpu_eval(src, config, weight, folder):
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, JAX_PLATFORMS="cuda", CUDA_VISIBLE_DEVICES="0",
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    launcher = ('import jax,runpy; print(jax.default_backend(),jax.devices()); '
                'runpy.run_path("evaluate_actuator_so101.py",run_name="__main__")')
    with (folder / "run.log").open("w") as log:
        subprocess.run([sys.executable, "-B", "-u", "-c", launcher, "--config", str(config),
                        "--model_path", str(weight), "--output", str(folder / "report.json"),
                        "--dump_rollout", str(folder / "dumps")], env=env, cwd=src,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted official NeuralActuator directory")
    parser.add_argument("--extras", type=Path, help="Optional second checkpoint location")
    parser.add_argument("--run", action="store_true", help="Rerun diagnostics, including two CUDA runs")
    parser.add_argument("--write", action="store_true", help="Replace the derived results table")
    args = parser.parse_args()
    src = args.source.resolve()
    blobs = verify_source(src)
    sys.path.insert(0, str(src))
    base = src / "configs/so101_weight.yaml"
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    require(not cfg["use_residual_torque"] and "torque_constant" not in cfg, "config changed")
    require(cfg["current_source"] == "load", "signed load required")
    weights = {}
    for name in [DIRECT, RESIDUAL]:
        file = src / "checkpoints" / (name + ".pkl")
        if not file.is_file() and args.extras:
            file = args.extras.resolve() / file.name
        architecture(name, file, cfg, 6, "diagnostic")
        weights[name] = file
    train, _, test = splits(cfg, blobs)
    train_hash = {blobs[t] for t in train}
    require(len(test) == 6, "six tasks required")
    cpu = {}
    rows = []
    for setting, name, cache in [("direct_cpu", DIRECT, "so101_weight"),
                                 ("disabled", RESIDUAL, "residual_disabled"),
                                 ("assumed", RESIDUAL, "residual_assumed"),
                                 ("direct_gpu", DIRECT, "direct_gpu")]:
        folder = CACHE / cache
        config = base
        current = cfg.copy()
        if setting == "assumed":
            config = folder / "sensitivity.yaml"
            current.update(use_residual_torque=True, torque_constant=ASSUMPTION)
            if args.run:
                folder.mkdir(parents=True, exist_ok=True)
                config.write_text(yaml.safe_dump(current, sort_keys=False), encoding="utf-8")
            require(yaml.safe_load(config.read_text(encoding="utf-8")) == current, "config drift")
        if setting == "direct_gpu":
            repeat = CACHE / "direct_gpu_repeat"
            for run in [folder, repeat]:
                if args.run:
                    gpu_eval(src, config, weights[name], run)
                require("gpu [CudaDevice" in (run / "run.log").read_text(), "CUDA backend")
            print("Identical repeated GPU JSON:",
                  (repeat / "report.json").read_bytes() == (folder / "report.json").read_bytes())
        elif args.run and (setting != "direct_cpu" or not (folder / "report.json").is_file()):
            run_eval(src, name, str(config), weights[name], folder)
        log = (folder / "run.log").read_text(encoding="utf-8")
        require(weights[name].name in log and "Using EMA parameters" not in log, "checkpoint")
        report = json.loads((folder / "report.json").read_text())
        require(set(report) == set(test) | {"AVERAGE"}, "unexpected task")
        for task, path in test.items():
            require(blobs[path] not in train_hash, task)
            checked = check_scores(src, path, folder, task, report[task])
            pair = dict(first_delta_deg="", max_delta_deg="")
            if name == DIRECT:
                with np.load(folder / "dumps" / f"{task}_rollout.npz", allow_pickle=False) as d:
                    if setting == "direct_cpu":
                        cpu[task] = d["sim_q"], d["gt_q"]
                    else:
                        np.testing.assert_array_equal(cpu[task][1], d["gt_q"])
                        delta = np.rad2deg(np.abs(cpu[task][0] - d["sim_q"]))
                        pair = dict(first_delta_deg=float(delta[0].max()), max_delta_deg=float(delta.max()))
            rows.append(dict(setting=setting, model=name, task=task, blob=blobs[path],
                             assumed_Nm_per_1000=current.get("torque_constant", ""),
                             **pair, **checked))
        angles = np.array([[r[f"J{i}_deg"] for i in range(1, 7)] for r in rows[-6:]])
        print(setting, "mean, worst joint, worst cell, mean force", angles.mean(),
              angles.mean(0).max(), angles.max(), np.mean([r["xyz_N"] for r in rows[-6:]]))
    require(sum(r["steps"] for r in rows) == 16280, "incomplete rollouts")
    output("residual", rows, args.write)


if __name__ == "__main__":
    main()
