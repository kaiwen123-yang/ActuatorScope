"""PiPER-H passive six-axis capture contract and separate PiPER-L table verification."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from tools.bench.replay import ROOT, align, check, read_csv, write_table

ORDER = [f"joint{i+1}" for i in range(6)]


def check_meta(meta):
    check(meta["model"] == "PiPER-H" and meta["order"] == ORDER, "model or joint order")
    check(meta["units"] == "rad" and meta["host_clock"] == "monotonic", "coordinate or clock")
    check(all(meta[k] and meta[k] != "NA" for k in
              ("sdk", "firmware", "config_id", "reference_side", "load_id")), "unresolved version")
    check(meta["mode"] in ("position", "configurable_gain"), "unknown arm interface")
    check(meta["mode"] in meta["documented_modes"], "unsupported interface")


def receive(meta, packets, cutoff, max_age):
    """Align observed per-joint updates by availability. All times use a single monotonic clock."""
    check_meta(meta)
    check(np.isfinite(cutoff) and np.isfinite(max_age) and max_age >= 0, "decision time")
    last, seen, sequence = {}, {}, {}
    previous = -np.inf
    repeats = 0
    for p in packets:
        t = float(p["t_available"])
        check(np.isfinite(t), "packet timestamp")
        if t > cutoff:
            continue
        check(t >= previous, "receipt clock reset")
        previous = t
        axis = p["joint"]
        check(axis in ORDER and p["kind"] == "q_feedback", "unexpected channel")
        check(p["config_id"] == meta["config_id"], "configuration mismatch")
        value = float(p["q_rad"])
        check(np.isfinite(value), "invalid angle")
        if p["source_seq"] not in ("NA", "", None):
            key = axis, int(p["source_seq"])
            if key in seen:
                check(seen[key] == value, "inconsistent repeated packet")
                repeats += 1
                continue
            check(key[1] > sequence.get(axis, -1), "unresolved packet order or counter wrap")
            sequence[axis] = key[1]
            seen[key] = value
        last[axis] = t, value
    ages = np.array([cutoff-last[j][0] if j in last else np.inf for j in ORDER])
    valid = ages <= max_age
    q = np.array([last[j][1] if ok else np.nan for j, ok in zip(ORDER, valid)])
    return q, valid, ages, repeats


def frames_at(pulses, frames, cutoff, residual_limit_s=.002):
    """Map video PTS to the same host domain, retaining the actual availability constraint."""
    clock = align(pulses, residual_limit_s, cutoff)
    visible, pts, previous = [], -np.inf, -np.inf
    for f in frames:
        when = float(f["t_available"])
        check(np.isfinite(when), "video availability")
        if when > cutoff:
            continue
        stamp = float(f["pts_s"])
        check(f["clock_id"] == pulses[0]["clock_id"] and stamp > pts and when >= previous,
              "video domain or order")
        pts, previous = stamp, when
        sampled = clock.host(stamp)
        check(sampled <= when+residual_limit_s, "frame time later than receipt")
        if sampled <= cutoff:
            visible.append((f["frame_id"], sampled, when))
    return visible, clock


def verify_L(recomputed, out):
    """Compare byte and numerical agreement. Never overwrite the original tables."""
    rows = []
    files = {"audit": 5, "overlap": 12, "scores": 42}
    for name, length in files.items():
        filename = f"piper_{name}.csv"
        new = recomputed/filename
        old = ROOT/"results/p09_external"/filename
        x, y = read_csv(old), read_csv(new)
        check(len(x) == len(y) == length and x[0].keys() == y[0].keys(), "table shape")
        changes = Counter()
        svd_error, numeric_error = 0., 0.
        for u, v in zip(x, y):
            for k in u:
                if u[k] == v[k]:
                    continue
                changes[k] += 1
                if k == "sv2_div_sv1":
                    svd_error = max(svd_error, abs(float(u[k])-float(v[k])))
                elif k.endswith("_mrad") or k == "max_abs_PD_discrepancy":
                    numeric_error = max(numeric_error, abs(float(u[k])-float(v[k])))
                else:
                    raise ValueError(f"unexpected difference {name} {k}")
        check(svd_error < 1e-14 and numeric_error < 1e-8, "outside replication tolerance")
        rows.append(dict(source="PiPER-L_and_aux", table=name, rows=length,
                         byte_equal=int(old.read_bytes() == new.read_bytes()),
                         changed_cells=sum(changes.values()), max_svd_ratio_delta=svd_error,
                         max_other_numeric_delta=numeric_error,
                         computed_sha256=hashlib.sha256(new.read_bytes()).hexdigest()))
    write_table(out/"p11_arm_L.csv", rows)


def demo(out):
    meta = dict(model="PiPER-H", order=ORDER, units="rad", host_clock="monotonic",
                sdk="synthetic", firmware="synthetic", config_id="fiction", load_id="sim",
                reference_side="simulated_link", mode="position", documented_modes=["position"])
    packets = []
    for i in range(200):
        for j in range(6):
            p = dict(joint=ORDER[j], config_id="fiction", kind="q_feedback",
                     t_available=i*.005+j*.0002, source_seq=i, q_rad=.1*np.sin(i*.05+j))
            packets.append(p)
            if i % 20 == 0:
                packets.append(dict(p))
    ticks = np.arange(0., 1., .001)
    aligned = [receive(meta, packets, t, .006) for t in ticks]
    accepted = sum(int(valid.all()) for _, valid, _, _ in aligned)
    check(not aligned[0][1].all() and aligned[-1][-1] == 60, "sequence masking")
    check(not receive(meta, packets, 2., .005)[1].any(), "stale data")
    tick = .83
    snapshot = receive(meta, packets, tick, .006)
    altered = [p if p["t_available"] <= tick else dict(p, q_rad="nan") for p in packets]
    np.testing.assert_array_equal(snapshot[0], receive(meta, altered, tick, .006)[0])
    pulses = [dict(sync_event=i, local_s=(i*.04+.05-.023)/1.000042, clock_id="camera",
                   host_s=i*.04+.05+.0007*np.cos(i), t_available=i*.04+.06) for i in range(30)]
    frames = [dict(clock_id="camera", frame_id=i, pts_s=(i/60-.023)/1.000042,
                   t_available=i/60+.024) for i in range(64)]
    visible, clock = frames_at(pulses, frames, 1.)
    check(visible[-1][0] == 58 and len(visible) == 59, "video latency")
    corrupt = [dict(s, local_s=s["local_s"]+.012) if i == 6 else s for i, s in enumerate(pulses)]
    negatives = [
        lambda: check_meta(dict(meta, model="PiPER-L")),
        lambda: check_meta(dict(meta, order=ORDER[::-1])),
        lambda: check_meta(dict(meta, mode="configurable_gain")),
        lambda: check_meta(dict(meta, firmware="NA")),
        lambda: receive(meta, [packets[0], dict(packets[0], q_rad=2.)], 1., .001),
        lambda: receive(meta, [dict(packets[0], source_seq=1), packets[0]], 1., .001),
        lambda: frames_at(corrupt, frames, 1.),
        lambda: frames_at(pulses, [dict(frames[0], clock_id="other")], 1.),
    ]
    for invalid in negatives:
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    row = dict(scope="synthetic", axes=6, decisions=len(ticks), all_six_visible=accepted,
               stream_packets=len(packets), verified_duplicates=aligned[-1][-1], video_frames=len(frames),
               video_visible=len(visible), triggers=clock.count, max_sync_us=clock.worst_s*1e6,
               injected_error_cases=len(negatives), rejected=len(negatives),
               HW_position_verified=None, HW_gain_verified=None)
    write_table(out/"p11_arm_replay.csv", [row])
    print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--piper-l", type=Path, help="P09 recomputation directory")
    p.add_argument("--record", type=Path, help="PiPER-H passive log directory")
    p.add_argument("--cutoff", type=float)
    p.add_argument("--max-age", type=float)
    args = p.parse_args()
    if args.record:
        folder = args.record
        if args.cutoff is None or args.max_age is None:
            p.error("provide --cutoff and --max-age")
        metadata = json.loads((folder/"meta.json").read_text(encoding="utf-8"))
        _, mask, _, count = receive(metadata, read_csv(folder/"feedback.csv"), args.cutoff, args.max_age)
        print("available joints", int(mask.sum()), "sequence duplicates", count)
        if (folder/"frames.csv").exists():
            v, c = frames_at(read_csv(folder/"sync.csv"), read_csv(folder/"frames.csv"), args.cutoff)
            print("visible frames", len(v), "worst sync residual ms", c.worst_s*1e3)
    else:
        demo(args.out)
        if args.piper_l:
            verify_L(args.piper_l, args.out)
