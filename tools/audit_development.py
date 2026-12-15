"""Reconcile v1/J/v3 development arrays and the receive-clock interpretation.
Run after rebuilding the development sets. Test response paths are never constructed.
"""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / "results" / (name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_sha(a, rows, name):
    assert a.shape[-1] == len(rows) and np.isfinite(a).all()
    for k, row in enumerate(rows):
        b = np.asarray(a[..., k], dtype="<f4")
        if sha256(b.tobytes(order="F")).hexdigest() != row[name + "_sha256"]:
            raise ValueError(f"{name}: inconsistent {row['trace_id']}")
    return len(rows)


def verify(manifest, folder, source=""):
    items = table(manifest)
    count = 0
    for fold in ("train", "val"):
        path = ROOT / "data" / "raw" / folder / source / fold
        rows = [r for r in items if r["split"] == fold and r.get("source", "") == source]
        assert rows and [int(r["local_column"]) for r in rows] == list(range(1, len(rows)+1))
        s = loadmat(path / "signals.mat")
        y = loadmat(path / "truth.mat", variable_names=["truth"])["truth"]
        arrays = dict(truth=y)
        if folder == "continuous_v3":
            arrays.update(past=s["past"], stress=s["stress"], plan=s["plan"])
            if fold == "val":
                receivers(s, y, rows)
        else:
            command = s["signals"][:, 0, :]
            arrays.update(signals=s["signals"], command=command)
            if folder == "ak60_v1":
                arrays.update(future=command[1000:])
        count += sum(check_sha(a, rows, name) for name, a in arrays.items())
    print(f"{folder}/{source} development SHA256: {count}")
    return count


def receivers(signals, truth, rows):
    choice = table("choice_pairs")
    parents = np.array([r["parent_id"] for r in rows[::2]])
    assert [r["pair"] for r in choice] == [r["pair_id"] for r in rows[::2]]
    assert np.array_equal(signals["plan"][:, ::2], signals["plan"][:, 1::2])
    for profile in ("past", "stress"):
        for span in (10, 50, 200):
            ticks = np.rint(signals[profile][-span:, 7, :]*1000).astype(int)
            early = ticks < 600-span
            print(profile, span, "ms: preceding source ticks / slots", early.sum(), "/", early.size,
                  "traces", early.any(0).sum(), "/", len(rows))
    q = truth[:, 0, :].astype(float)
    half = 500 * np.sqrt(np.mean((q[:, ::2]-q[:, 1::2])**2, axis=0))
    for key, width in (("same10", 5), ("same10_i", 7)):
        x = signals["past"][-10:, :width]
        same = (x[:, :, ::2] == x[:, :, 1::2]).all(axis=(0, 1))
        assert np.array_equal(same, [int(r[key]) for r in choice])
        print(key, "matched pairs, parents, matched and all-pair lower bounds (mrad):",
              same.sum(), len(set(parents[same])), half[same].mean(), np.mean(half*same))
    for split in ("train", "val"):
        speeds = {r["parent_id"]: float(r["entrySpeed"]) for r in table("continuous_manifest")
                  if r["split"] == split}
        print(split, "configured entry speed above 0.75 rad/s:", sum(abs(v)>.75 for v in speeds.values()),
              "/", len(speeds))


if __name__ == "__main__":
    total = verify("ak60_manifest", "ak60_v1")
    total += sum(verify("jitter_manifest", "jitter_v2", s) for s in ("ideal", "sampled"))
    total += verify("continuous_manifest", "continuous_v3")
    assert total == 7424
    print(f"PASS {total} development hashes")
