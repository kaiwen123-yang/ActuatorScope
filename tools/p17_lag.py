"""Fixed-tail action separability, conditional on the same cut (simulation only)."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
STAGES = ("entered", "filtered", "target", "ramp", "raw", "effort", "sensor", "packet")
MASKS = ("original", "delay1", "filter1", "speed_free", "accel_free")
WINDOWS = (17, 34, 51, 100, 200)


def first(a):
    return np.where(np.any(a != a[:, :1], axis=1), np.arange(200), 200).min(axis=1)


def measure(d, src, noise, mask):
    from p16_shadow import data
    from p16_visible import visible
    p = d["params"].copy()
    for bit, col, value in [(1, 7, 1.), (2, 10, 1.), (4, 11, 1e4), (8, 12, 1e8)]:
        if mask & bit:
            p[:, col] = value
    u, g, x = d["plan"], d["gain"], d["cut"]
    _, mid, h = data.fam.simulate(x, p, u[:, :, :17], g, True)
    _, _, tail = data.fam.simulate(mid.reshape(-1, 19), p.repeat(7, 0),
                                    u[:, :1, 17:].repeat(7, 0), g[:, :1].repeat(7, 0), True)
    tr = np.concatenate((h, tail.reshape(len(p), 7, 183, 9)), axis=2)
    eff = tr[:, :, :, 7]
    # Independent reconstruction of the internal command path in p11_step.cpp.
    pos, v, f = [np.tile(x[:, j, None], (1, 7)) for j in (6, 7, 10)]
    filt, target, ramp = (np.empty_like(eff) for _ in range(3))
    vmax, dv = p[:, 11, None], p[:, 12, None] * .001
    for t in range(200):
        f += p[:, 10, None] * (eff[:, :, t] - f)
        desired = np.clip((f - pos) * 1000, -vmax, vmax)
        v += np.clip(desired - v, -dv, dv)
        pos += .001 * v
        filt[:, :, t], target[:, :, t], ramp[:, :, t] = f, desired, pos
    mode = p[:, 8, None, None]
    kp, kd = p[:, 0, None, None], p[:, 1, None, None]
    err, vel = ramp - tr[:, :, :, 0], tr[:, :, :, 5]
    raw = np.where(mode == 2, kd*(np.clip(kp/kd*err, -7., 7.)-vel), kp*err-kd*vel)
    raw += np.where(mode == 0, 0., tr[:, :, :, 6])
    np.testing.assert_array_equal(raw, tr[:, :, :, 3])
    lim = tr[:, :, :, 4]
    sat = np.clip(raw, -lim, lim)
    sensor = np.minimum(first(tr[:, :, :, 0]), first(tr[:, :, :, 1]))
    packet = np.array([visible(tr[i:i+1], d["rx"][i, -1, 6], src[i], noise[i])[1][0]
                       for i in range(len(p))])
    result = np.stack([first(y) for y in (eff, filt, target, ramp, raw, sat)]
                      + [sensor, packet], axis=1)
    assert np.all(np.diff(result, axis=1) >= 0)
    return result.astype("u1")


def generate():
    from unittest.mock import patch
    from p16_shadow import SEED, engine, data, disturbance
    e = engine()
    data.fam._LIB = e.lib.rollout
    values, unique = [], []
    for offset in range(0, 128, 8):
        with patch.dict(data.SPLITS, {"old": (SEED, 128)}):
            d, _ = data.raw("old", offset, 8)
        s, z = disturbance(d, SEED)
        # Gain changes the effective held target, even when plan indices agree.
        hold = np.clip(d["plan"][:, :, 0] + d["gain"] *
                       (d["plan"][:, :, 0] - d["cut"][:, 15, None]), -.34, .34)
        cmd = np.where(d["gain"][:, :, None] == 0, d["plan"][:, :, :17], hold[:, :, None])
        unique.extend(len(np.unique(row, axis=0)) for row in cmd)
        values.append(np.stack([measure(d, s, z, m) for m in range(16)], axis=1))
        print(offset + 8, flush=True)
    firsts = np.concatenate(values)
    assert np.all((firsts[:, 0, 0] < 200) == (np.array(unique) > 1))
    np.savez_compressed(OUT / "p17_lag.npz", first=firsts, unique=np.asarray(unique, dtype="u1"))


def score(write=False):
    with np.load(OUT / "p17_lag.npz", allow_pickle=False) as data:
        v, n = data["first"], data["unique"]
    assert v.shape == (1024, 16, 8) and np.all(np.diff(v.astype(int), axis=2) >= 0)
    with np.load(OUT / "p16_visible.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["first"][:, 0], v[:256, 0, -1])
    ref = json.loads((OUT / "p16_lag.json").read_text())["first_valid_ms"]
    np.testing.assert_array_equal(ref, v[256:, 0, -1])
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(["panel", "group", "mask", "stage", "n", "mean_distinct_commands", *WINDOWS])
    for panel, sl in (("pilot", slice(0, 256)), ("repeat", slice(256, 1024))):
        x, counts = v[sl], n[sl]
        with np.load(OUT / ("p16_shadow.npz" if panel == "pilot" else "p16_recheck.npz")) as f:
            gap = np.ptp(f["q"], axis=1)
        task = np.arange(len(x)) // 8 % 4 + 1
        for group, idx in [("all", task > 0), ("gap_gt1", gap > 1)] + [
                (f"T{k}", task == k) for k in range(1, 5)]:
            for m in range(16):
                for j, stage in enumerate(STAGES):
                    if m and j != 7:
                        continue
                    w.writerow([panel, group, m, stage, int(idx.sum()), round(counts[idx].mean(), 5),
                                *[(x[idx, m, j] < t).sum() for t in WINDOWS]])
    dest = OUT / "p17_lag.csv"
    if write:
        dest.write_bytes(stream.getvalue().encode())
    assert dest.read_bytes() == stream.getvalue().encode()
    print("PASS 256 + 768 first packet timestamps, 16 interventions and stage ordering")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate()
    score(args.generate)
