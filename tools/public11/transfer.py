"""AS-P11PT. Freeze simulated encoders and extract per-axis historical features.

Run from the repository root with python -B -m tools.public11.transfer.
Only typed public development records, never calibration or confirmation responses.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from tools.fork.model import ForkFormer
from . import records, panel
from .records import require, sha


ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results"
PANELS = ("sts", "xl330", "pace", "ur5", "omx", "so101", "franka", "kr300")
SEEDS = (5101, 5102, 5103)
VARIANTS = ("fork", "transformer", "gru")
STAGES = ("best", "last", "random")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, obj):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(folder, info):
    return info.get("status") == "done" and info.get("exit") == 0 and bool(info["files"]) and all(
        (folder/name).is_file() and digest(folder/name) == value for name, value in info["files"].items())


def source(name, raw, na):
    if name in ("omx", "so101", "franka"):
        return records.nad(na, name)
    if name in ("xl330", "sts"):
        return records.bam(raw, name)
    return getattr(records, name)(raw)


def history(t, q, u, cuts):
    """Causal last-sample projection. Unmeasured current/quantizer set to zero."""
    grid = t[cuts, None] + (np.arange(120)-119)*1_000_000
    ix = np.searchsorted(t, grid, side="right")-1
    require(np.all(ix >= 0) and np.all(t[ix] <= grid) and np.all(ix[:, -1] == cuts), "future sample")
    delta = np.diff(ix, axis=1)
    valid = np.column_stack((np.ones(len(ix), bool), delta > 0))
    # The derivative updates only on arrival of a new sample, never from a future point.
    elapsed = np.diff(t[ix], axis=1)*1e-9
    vel = np.diff(q[ix], axis=1) / np.where(elapsed > 0, elapsed, 1.)[:, :, None]
    rx = np.zeros((len(ix), q.shape[1], 120, 8), dtype=np.float32)
    for j, a in enumerate((u, q)):
        rx[..., j] = (a[ix] - q[cuts, None]).transpose(0, 2, 1)
    rx[:, :, 1:, 2] = vel.transpose(0, 2, 1)
    rx[..., 3] = ((grid-t[ix])*1e-9)[:, None]
    rx[..., 4] = (~valid)[:, None]
    require(np.isfinite(rx).all(), "invalid history")
    return rx


def extract(r, expected):
    # Use the identical cuts and labels of P11P. No future goals or auxiliary
    # channels are retained in the feature cache.
    w = panel.make(r)
    for k in ("sha256", "target_sha256", "prefix_sha256", "cuts", "axes"):
        require(str(w.audit[k]) == expected[k], f"{k} mismatch in {r.key}")
    keep = np.r_[np.diff(r.t)>0, True]
    t = np.rint((r.t[keep]-r.t[keep][0])*1e9).astype(np.int64)
    q, u = r.q[keep], r.u[keep]
    i = np.searchsorted(t, 160_000_000)
    cuts = []
    while i < len(t) and t[i]+200_000_000 <= t[-1]:
        cuts.append(i)
        i = np.searchsorted(t, t[i]+200_000_000)
    cuts = np.asarray(cuts)
    require(len(cuts) == len(w.y), "misaligned windows")
    rx = history(t, q, u, cuts)
    for j in (0, len(cuts)//2, len(cuts)-1):
        end = cuts[j]+1
        past = history(t[:end], q[:end], u[:end], cuts[j:j+1])
        np.testing.assert_array_equal(past[0], rx[j])
    return rx, w.y.transpose(0, 2, 1)*1000


def prepare(name, args):
    root = args.work / name
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "input.done"
    ref = [r for r in read_csv(TABLES/"p11_public_inputs.csv") if r["dataset"] == name]
    memberships = [r for r in read_csv(TABLES/"p11_public_splits.csv") if r["dataset"] == name]
    members = {r["record"] for r in memberships}
    expected = {r["record"]: r for r in ref if r["record"] in members}
    deps = dict(version=args.version, signature=sha(json.dumps([ref, memberships], sort_keys=True).encode()))
    if manifest.exists():
        m = read(manifest)
        require(args.resume and m["deps"] == deps and verified(root, m), "invalid input cache")
        return m
    n = sum(int(row["cuts"]) for row in expected.values())
    d = int(ref[0]["axes"])
    rx = np.lib.format.open_memmap(root/"rx.npy", mode="w+", dtype="f", shape=(n, d, 120, 8))
    y = np.lib.format.open_memmap(root/"y.npy", mode="w+", dtype="d", shape=(n, d, 10))
    ids = {}
    i = 0
    for r in source(name, args.raw, args.na):
        if r.key not in expected:
            continue
        require(r.key not in ids, "duplicate telemetry")
        x, target = extract(r, expected[r.key])
        j = i+len(x)
        rx[i:j], y[i:j] = x, target
        ids[r.key] = [i, j]
        i = j
        save(root/"input.heartbeat", dict(time=time.time(), records=len(ids), cuts=i))
    require(i == n and set(ids) == members, "missing input")
    rx.flush()
    y.flush()
    z = dict(dataset=name, ids=ids, cuts=n, axes=d, source_records=len(ref),
             min_events=int(np.min((rx[:, 0, :, 4] == 0).sum(1))),
             mean_events=float(np.mean((rx[:, 0, :, 4] == 0).sum(1))),
             deps=deps, status="done", exit=0,
             files={f:digest(root/f) for f in ("rx.npy", "y.npy")})
    save(manifest, z)
    return z


def setup(variant, seed, stage, folder):
    torch.manual_seed(seed)
    net = ForkFormer(variant).cpu().eval()
    job = folder/f"{variant}_{seed}_20000"
    meta = read(job/"train.done")
    require(meta["status"] == "done" and meta["exit_code"] == 0 and meta["updates"] == 20000 and
            meta["model"] == variant and meta["seed"] == seed and meta["hardware_feedback"] is False and
            meta["parents"] == "0..511" and meta["val"] == "512..639", "training contract")
    require(all(digest(job/k) == value for k, value in meta["outputs"].items()), "changed training file")
    if stage == "random":
        step = 0
        checkpoint = "none"
    else:
        f = job/f"{stage}.pt"
        saved = torch.load(f, map_location="cpu", weights_only=True)
        step = saved["step"]
        require(saved["config"] == meta["config_sha"] and
                step == (meta["best_step"] if stage == "best" else 20000), "incompatible weights")
        net.load_state_dict(saved["model"], strict=True)
        checkpoint = meta["outputs"][f.name]
    # No gradient and no call to forward, where physical hypotheses would be required.
    net.requires_grad_(False)
    model_sha = sha(b"".join(v.numpy().tobytes() for v in net.state_dict().values()))
    return net, dict(variant=variant, seed=seed, stage=stage, step=step, checkpoint=checkpoint,
                     weights_sha256=model_sha, simulation_commit=meta["source_commit"],
                     training_config=meta["config_sha"], inputs_sha256=meta["inputs_sha"],
                     sample_sha256=meta["sample_sha"], torch_version=str(torch.__version__))


def worker(name, variant, seed, stage, args):
    torch.set_num_threads(1)
    base = args.work/name
    tag = f"{variant}-{stage}-{seed}"
    root = base/tag
    root.mkdir(exist_ok=True)
    net, info = setup(variant, seed, stage, args.train)
    inputs = read(base/"input.done")
    require(inputs["deps"]["version"] == args.version, "changed feature source")
    deps = dict(job=tag, source=args.version, inputs=inputs["files"]["rx.npy"], model=info)
    done = root/"feature.done"
    if done.exists():
        record = read(done)
        require(args.resume and record["deps"] == deps and verified(root, record), "invalid feature cache")
        return "REUSED", name, tag
    x = np.load(base/"rx.npy", mmap_mode="c", allow_pickle=False).reshape(-1, 120, 8)
    shape = (len(x), 48)
    target = root/"z.npy"
    ckpt = root/"feature.heartbeat"
    step = 0
    if ckpt.exists():
        ck = read(ckpt)
        require(args.resume and ck["deps"] == deps, "checkpoint fingerprint")
        z = np.lib.format.open_memmap(target, mode="r+")
        step = ck["step"]
        require(z.shape == shape and sha(z[:step].tobytes()) == ck["prefix"], "checkpoint prefix")
    else:
        z = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=shape)
    with torch.inference_mode():
        for i in range(step, len(x), 256):
            batch = torch.as_tensor(x[i:i+256])
            features = net.encode(batch, torch.zeros(len(batch), 80))[0]
            require(torch.isfinite(features).all(), "non-finite encoding")
            z[i:i+len(batch)] = features.numpy()
            if ((i//256) % 32 == 0) or i+len(batch) == len(x):
                z.flush()
                end = i+len(batch)
                save(ckpt, dict(step=end, prefix=sha(z[:end].tobytes()), deps=deps, time=time.time()))
    save(done, dict(status="done", exit=0, deps=deps, files={"z.npy":digest(target)}, n=len(x)))
    return "DONE", name, tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--na", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=ROOT/"local/p11/train")
    parser.add_argument("--datasets", nargs="+", choices=PANELS, default=PANELS)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.version = sha(json.dumps(dict(
        files=[digest(Path(f)) for f in (__file__, panel.__file__, records.__file__,
                                         ROOT/"tools/fork/model.py")],
        python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
        sort_keys=True).encode())
    args.work.mkdir(parents=True, exist_ok=True)
    jobs, failed = [], []
    require(len(set(args.datasets)) == len(args.datasets), "repeated dataset")
    # One writer per job. Split by panel first to make the complete smallest run available.
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for name in args.datasets:
            try:
                m = prepare(name, args)
                print("INPUT", name, len(m["ids"]), m["cuts"], m["axes"], flush=True)
                if not args.prepare_only:
                    for stage in STAGES:
                        for variant in VARIANTS:
                            for seed in SEEDS:
                                jobs.append(pool.submit(worker, name, variant, seed, stage, args))
            except Exception:
                traceback.print_exc()
                failed.append(name)
        for result in as_completed(jobs):
            try:
                print(*result.result(), flush=True)
            except Exception:
                traceback.print_exc()
                failed.append("feature")
    if failed:
        raise SystemExit(f"failed: {failed}")
    print("PASS", len(jobs), "feature caches", flush=True)


if __name__ == "__main__":
    main()
