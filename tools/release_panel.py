"""AS-008NB: verify external release assets and independently check full-trajectory metrics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                  PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "local" / "release_panel"
os.environ["XDG_CACHE_HOME"] = str(CACHE / ".cache")
os.environ["MPLCONFIGDIR"] = str(CACHE / ".mpl")
TREE = "5ba9231c0fa968d5d4ad336bc62ce5af90ab5cc8faeedb26aa78c43591d94ae8"
# Each digest is the published checkpoint SHA-256, checked before opening the trusted release.
ASSETS = {
    "omx_no_load_no_gripper": "4c5426ea22c1d46c1aad12cd094e0614540934f2d6445940118519372e6c8848",
    "omx_no_load_with_gripper": "ad5a99e6373b1b341b649425134dde1f1dbb3e8d754a98054805842b021f2d62",
    "omx_force_sensor": "edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776",
    "omx_motor_condition": "1a4886b324fc51d0867dd5156599c03a373d6df03f02e2f089c285c64d67a291",
    "omx_pick_place": "ab62e141700fa67230170f758a79dc15ef24ff264d8669ba61a3b0d745c30acd",
    "so101_weight": "3389cf2f41bf2e97e3ebb59cf7439a7da87308006696d922d700cc2b46d3f1f6",
    "so101_weight_extended": "42ddb7d96faa6fd36da820e78dedfa0fc3a59a9871115bbde3f2b0e26663eacf",
    "franka_lift_hold": "0894168cac986744b76d7d4e19d1995401cff4579aff63f49c54f7de447d64dd",
    "omx_weight_all": "851befafe0b33e330914eb6c1ad98a8bf26cab75778d7afc4a76ef2c725e12f3",
    "omx_weight_all_ema": "e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b",
    "so101_weight_residual": "e81e86a2a2f190e6163157ea0ac4232f9388070aad0dd0a355f10772ca76096d",
}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def verify_source(src):
    files = set()
    for folder in ("models", "configs", "data", "robot", "robot_so101", "robot_franka"):
        files.update(f.relative_to(src).as_posix() for f in (src / folder).rglob("*")
                     if f.is_file() and "__pycache__" not in f.parts)
    files.update(["evaluate_actuator.py", "evaluate_actuator_franka.py",
                  "evaluate_actuator_so101.py", "eval_motor_condition_baselines.py"])
    blobs = {}
    for name in sorted(files):
        data = (src / name).read_bytes()
        blobs[name] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    manifest = "".join(f"{name} {digest}\n" for name, digest in blobs.items()).encode()
    require(len(files) == 611 and hashlib.sha256(manifest).hexdigest() == TREE, "release tree")
    return blobs


def architecture(name, checkpoint, cfg, joints, status):
    # Test the external class itself. The deterministic probe has no physical interpretation.
    from models import create_model
    import jax
    require(jax.default_backend() == "cpu", "CPU backend required")
    data = checkpoint.read_bytes()
    require(hashlib.sha256(data).hexdigest() == ASSETS[name], f"digest {name}")
    package = pickle.loads(data)
    params = package["params"]
    leaves = jax.tree.leaves(params)
    size = sum(a.size for a in leaves)
    width = cfg["feature_dim"]
    require((width, size) in [(36, 1441838), (42, 1443280), (52, 1445490)], name)
    require(len(leaves) == 85 and all(np.isfinite(a).all() for a in leaves), name)
    require(not cfg.get("use_ema_params", False), "expected default field")
    options = ["model_type", "num_heads", "hidden_dim", "latent_dim", "num_layers",
               "d_ff", "pool_type", "dropout_rate", "use_gated_attention"]
    model = create_model(**{k: cfg[k] for k in options}, n_joints=joints)
    require(type(model).__name__ == "TransformerActuator", name)
    features = np.linspace(-1, 1, 9 * width, dtype="f").reshape(1, 9, width)
    tau, gated, raw, gate, cond, state = model.apply(
        params, features[:, :-1].reshape(1, -1), features[:, -1], training=False)
    require(state is None and tau.shape == cond.shape == (1, joints), name)
    require(raw.shape == gated.shape == (1, 3) and gate.shape == (1, 1), name)
    np.testing.assert_allclose(gated, gate * raw, atol=1e-7, rtol=0, equal_nan=False)
    tree = params["params"]
    require(tree["LearnablePositionalEncoding_0"]["pos_embedding"].shape == (16, 192), name)
    for i in range(4):
        layer = tree[f"TransformerEncoderLayer_{i}"]
        require(sum(a.size for a in jax.tree.leaves(layer)) == 334080, name)
        attention = layer["GatedMultiHeadAttention_0"]
        require(sum(a.size for a in jax.tree.leaves(attention)) == 185280, name)
    return dict(model=name, score=status, sha256=ASSETS[name], features=width, outputs=joints,
                arrays=len(leaves), parameters=size, bytes=len(data), norm="feature_mean" in package,
                gate_product_checked=True)


def run_eval(src, case, cfg_file, weight, folder):
    folder.mkdir(exist_ok=True, parents=True)
    platform = case.split("_")[0]
    script = "evaluate_actuator" + ("" if platform == "omx" else "_" + platform) + ".py"
    report = folder / "report.json"
    command = [sys.executable, "-B", "-u", script, "--config", cfg_file, "--model_path", str(weight),
               "--output", str(report), "--dump_rollout", str(folder / "dumps")]
    with (folder / "run.log").open("w") as f:
        subprocess.run(command, check=True, cwd=src, stdout=f, stderr=subprocess.STDOUT)
    if case == "omx_motor_condition":
        # The official SVC enables probability calibration without specifying a random state.
        seed = ('import runpy,numpy as np; np.random.seed(882); '
                'runpy.run_path("eval_motor_condition_baselines.py",run_name="__main__")')
        with (folder / "controls.log").open("w") as f:
            subprocess.run([sys.executable, "-B", "-c", seed, "--ours_json", str(report),
                            "--output", str(folder / "controls.json")], cwd=src, check=True,
                           stdout=f, stderr=subprocess.STDOUT)


def splits(cfg, blobs):
    if "task_dirs" not in cfg:
        return cfg["datasets"], cfg["val_datasets"], cfg["test_datasets"]
    partitions = [[p for p in blobs if p.startswith(f"{folder}/{split}/")]
                  for split in ["train", "validation", "test"] for folder in cfg["task_dirs"]]
    n = len(cfg["task_dirs"])
    require([len(x) for x in partitions] == [8] * n + [1] * (2 * n), "SO101 folds")
    tests = {"_".join(folder.split("/")[-2:]): entry[0]
             for folder, entry in zip(cfg["task_dirs"], partitions[-n:])}
    return sum(partitions[:n], []), sum(partitions[n:2*n], []), tests

def check_task(case, cfg, src, folder, path, ref, blob, overlap, task):
    omx = case.startswith("omx")
    franka = case.startswith("franka")
    n = 4 if omx else 7 if franka else 6
    source = pd.read_csv(src / path)
    source.columns = source.columns.str.strip()
    if franka:
        source = source.iloc[int(len(source) * cfg["trim_start"]):
                             int(len(source) * (1 - cfg["trim_end"]))]
    steps = len(source) - 1
    require(steps == ref["n_steps"], task)
    q = source[[f"pos{i}" for i in range(1, n + 1)]].to_numpy()[1:]
    force = source[["force_x", "force_y", "force_z"]].to_numpy()[:-1]
    tagged = force != -999
    target = np.where(tagged, force, 0).astype("f")
    with np.load(folder / "dumps" / f"{task}_rollout.npz", allow_pickle=False) as d:
        sim = d["sim_q"]
        gate = d["gate"]
        pred = d["force_pred"]
        np.testing.assert_allclose(q, d["gt_q"][:, :n], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(d["force_gt"], target)
        require(sim.shape[0] == steps and pred.shape == target.shape, task)
        require(gate.size == steps and (gate >= 0).all() and (gate <= 1).all(), task)
    err = np.abs(np.rad2deg(sim[:, :n].astype(float) - q))
    grip = None
    if omx:
        grip = abs(sim[:, 4] * 1000.0 - source["aperture"].to_numpy()[1:])
    elif franka:
        grip = abs(sim[:, 7] - source["gripper_width"].to_numpy()[1:] * .04) * 1000
    f = abs(pred.astype(float) - target)
    windows = [100, 300, 500] if n == 6 else [10, 100, 200, 300, 400, 500, 600]
    for end in [*windows, None]:
        if end is not None and end > steps:
            continue
        suffix = f"@{end}" if end else ""
        mae = [*err[:end].mean(0), f[:end].mean(), f[:end, 2].mean()]
        keys = [f"J{i+1}" for i in range(n)] + ["Force", "ForceZ"]
        if grip is not None:
            keys.append(f"J{n+1}")
            mae.append(grip[:end].mean())
        np.testing.assert_allclose(mae, [ref[k+suffix] for k in keys],
                                   rtol=0, atol=2e-5, equal_nan=False)
    row = dict(model=case, task=task, blob=blob, matches_train=overlap, steps=steps,
               scored_windows=1 + sum(k <= steps for k in windows),
               nominal_ms=round(steps * cfg["data_dt"] * 1000, 3),
               tagged_x=tagged[:, 0].sum(), tagged_y=tagged[:, 1].sum(),
               tagged_z=tagged[:, 2].sum(), force_loss=cfg["force_loss_weight"],
               condition_loss=cfg["condition_loss_weight"], gate_loss=cfg["gate_loss_weight"])
    row.update({f"J{i}_deg": ref[f"J{i}"] if i <= n else "" for i in range(1, 8)})
    row.update(grip_mm=ref["J5"] if omx else "", xyz_N=ref["Force"], z_N=ref["ForceZ"],
               gate_mean=float(gate.mean()), gate_ge_half=int((gate >= .5).sum()))
    return row


def motor_controls(folder, neural):
    results = json.loads((folder / "controls.json").read_text())
    require((results["train_windows"], results["test_windows"]) == (601, 152), "controls")
    entries = []
    for method, score in [*results["baselines"].items(), ("NeuralActuator", neural)]:
        nn = method == "NeuralActuator"
        entries.append(dict(method=method, train_files=32 if nn else 16, test_files=4,
                            unit="step" if nn else "window64_stride32",
                            test_count=score["n_samples"] if nn else results["test_windows"],
                            **{k: score[k] for k in ["accuracy", "precision", "recall", "auc_roc"]}))
    return entries


def output(name, rows, write):
    path = ROOT / "results" / f"release_{name}.csv"
    if write:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open(encoding="utf-8", newline="") as f:
        prior = list(csv.DictReader(f))
    require(len(prior) == len(rows), name)
    for row, saved in zip(rows, prior):
        require(row.keys() == saved.keys(), name)
        for key, value in row.items():
            if isinstance(value, float):
                require(abs(value - float(saved[key])) <= 2e-5, f"{name} {key}")
            else:
                require(str(value) == saved[key], f"{name} {key}")
    print(name, len(rows), "verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted external NeuralActuator directory")
    parser.add_argument("--extras", type=Path, help="Second directory of release checkpoints")
    parser.add_argument("--run", action="store_true", help="Recompute all eight official panels")
    parser.add_argument("--write", action="store_true", help="Write derived CSVs after validation")
    args = parser.parse_args()
    src = args.source.resolve()
    blobs = verify_source(src)
    sys.path.insert(0, str(src))
    tasks, summary, assets, controls = [], [], [], []
    tested = set()
    for case in ASSETS:
        weight = src / "checkpoints" / (case + ".pkl")
        if not weight.exists() and args.extras:
            weight = args.extras.resolve() / weight.name
        platform = case.split("_")[0]
        joints = {"omx": 5, "so101": 6, "franka": 7}[platform]
        name = case.removeprefix("omx_").removesuffix("_ema").removesuffix("_residual")
        cfg_file = "configs/" + name.replace("so101_weight_extended", "so101_extended") + ".yaml"
        cfg = yaml.safe_load((src / cfg_file).read_text(encoding="utf-8"))
        status = "AS-008NB"
        if case.endswith("_residual"):
            status = "missing_residual_config"
        elif name == "weight_all":
            status = "AS-008NA"
        assets.append(architecture(case, weight, cfg, joints, status))
        train, val, test = splits(cfg, blobs)
        if status == "missing_residual_config":
            continue
        if status == "AS-008NA":
            require(len(test) == 9, "payload")
            prior = pd.read_csv(ROOT / "results" / "omx_tasks.csv")
            variant = "ema_file_default" if case.endswith("_ema") else "raw_file_default"
            require(set(prior.loc[prior.variant == variant, "task"]) == set(test), "AS-008NA")
            tested.update(test.values())
            continue
        folder = CACHE / case
        if args.run:
            run_eval(src, case, cfg_file, weight, folder)
        report = json.loads((folder / "report.json").read_text())
        require(set(test) == {k for k, v in report.items() if k != "AVERAGE" and "n_steps" in v}, case)
        if name == "motor_condition":
            controls = motor_controls(folder, report["CLASSIFICATION_J3"])
        train_hash = {blobs[t] for t in train}
        block = [check_task(case, cfg, src, folder, path, report[task], blobs[path],
                            blobs[path] in train_hash, task) for task, path in test.items()]
        tasks.extend(block)
        tested.update(test.values())
        frame = pd.DataFrame(block)
        angles = frame[[f"J{k+1}_deg" for k in range(4 if platform == "omx" else joints)]]
        np.testing.assert_allclose(angles.mean(), [report["AVERAGE"][f"J{i+1}"]
                                                   for i in range(angles.shape[1])])
        summary.append(dict(model=case, train=len(train), val=len(val),
                            val_shared_train=sum(blobs[p] in train_hash for p in val),
                            test=len(test), test_shared_train=sum(frame.matches_train),
                            steps=sum(frame.steps), mean_deg=angles.mean().mean(),
                            worst_joint_deg=angles.mean().max(), worst_cell_deg=angles.max().max(),
                            grip_mm=frame.grip_mm.mean() if platform == "omx" else "",
                            xyz_N=frame.xyz_N.mean() if cfg["force_loss_weight"] else "",
                            z_N=frame.z_N.mean() if cfg["force_loss_weight"] else ""))
    require(len(tasks) == 52 and sum(r["steps"] for r in tasks) == 41704, "rollout coverage")
    require(tested == {p for p in blobs if "/test/" in p and p.endswith(".csv")}, "test paths")
    require(len(tested) == 50 and len({blobs[t] for t in tested}) == 49, "unique test files")
    require(sum(row["matches_train"] for row in tasks) == 1, "cross-split collision")
    for name, rows in [("assets", assets), ("tasks", tasks), ("summary", summary), ("motor", controls)]:
        output(name, rows, args.write)


if __name__ == "__main__":
    main()
