"""Compare saved 50 Hz drive records in two listeners. Does not measure controller latency."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from tools.bench.p22_static import LINE


def timing(ns):
    return {str(p): float(v/1e3) for p, v in zip((0, 50, 95, 99, 100),
            np.percentile(ns, (0, 50, 95, 99, 100)))}


def evaluate(folder, raw, node):
    receipt = json.loads((folder/"receipt.json").read_text(encoding="ascii"))
    path = folder/"available.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("changed listener file")
    with path.open(encoding="ascii") as source:
        records = list(csv.DictReader(source))
    if not 0 <= node <= 255 or len(records) != receipt["rows"]:
        raise ValueError("node or row count")
    src = Counter()
    for text in raw.decode("ascii").splitlines():
        m = LINE.fullmatch(text.strip())
        if m and m[3] == receipt["iface"] and m[6] == "R" and m[4].upper() == f"{0x2900+node:08X}":
            src[int(m[1])*10**6+int(m[2][:6]), m[5].lower()] += 1
    data = []
    keys = Counter()
    others = drops = 0
    for r in records:
        drops = max(drops, int(r["socket_drop_report"] or 0))
        if int(r["flags"]) or len(r["raw_frame_hex"]) != 32:
            others += 1
            continue
        fid, n, payload = struct.unpack("<IB3x8s", bytes.fromhex(r["raw_frame_hex"]))
        if fid != 0x80002900+node or n != 8:
            others += 1
            continue
        k, t, w, z = (int(r[key]) for key in ("kernel_realtime_ns", "available_mono_ns",
                                              "realtime_ns", "after_clock_mono_ns"))
        data.append((k, t, w, z))
        keys[k//1000, payload.hex()] += 1
    if len(data) < 20:
        raise ValueError("too few status rows")
    k, t, w, z = np.asarray(data, dtype=np.int64).T
    if np.any(np.diff(k) <= 0) or np.any(np.diff(t) <= 0) or np.any(z < t):
        raise ValueError("nonmonotonic")
    # First complete 240 ms history ends at the last receive time in each window.
    # Windows overlap. A 17 ms interval starts at each eligible receive, excluding it.
    cut = t[t >= t[0]+240000000]
    history = np.searchsorted(t, cut, side="right")-np.searchsorted(t, cut-240000000, side="right")
    decision = t[t <= t[-1]-17000000]
    new = np.searchsorted(t, decision+17000000, side="right")-np.searchsorted(t, decision, side="right")
    def dist(samples):
        return dict(sorted(Counter(map(int, samples)).items()))
    return dict(total=len(records), status=len(k), other=others, max_reported_socket_drops=drops,
                one_to_one=sum(v == 1 and src[key] == 1 for key, v in keys.items()),
                identical_us_payload_pairs=sum((keys & src).values()), rate_hz=(len(t)-1)*1e9/(t[-1]-t[0]),
                available_gap_us=timing(np.diff(t)), kernel_gap_us=timing(np.diff(k)),
                recv_clock_bracket_us=timing(z-t), kernel_to_wall_read_us=timing(w-k),
                offset_range_us=float(np.ptp(w-t)/1000), status_in_prior_240ms=dist(history),
                new_status_within_17ms_of_rx=dist(new), receipt_sha256=receipt["sha256"],
                candump_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--node", type=int, required=True)
    args = p.parse_args()
    print(json.dumps(evaluate(args.folder, args.log.read_bytes(), args.node), indent=2, allow_nan=False))
