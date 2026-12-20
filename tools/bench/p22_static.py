"""Offline inventory of short candump -L [-x] -d logs. No socket or device access."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from tools.bench.replay import decode


LINE = re.compile(r"\((\d{1,15})\.(\d{6}|\d{9})\)\s+(\S+)\s+"
                  r"([0-9A-Fa-f]{3}|[0-9A-Fa-f]{8})#(\S*)(?:\s+([RT]))?")
DROP = re.compile(r"DROPCOUNT: dropped (\d+) CAN frames? on '([^']+)' socket \(total drops \d+\)")
DATA = re.compile(r"(?:[0-9a-fA-F]{2}){0,8}")


def spread(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), distinct=len(np.unique(a)), median=float(np.median(a)),
                sd=float(a.std()), peak_to_peak=float(np.ptp(a)))


def analyze(raw, iface, node=None):
    """Unknown direction is never upgraded to RX. Times are log stamps only."""
    if not iface or (node is not None and not 0 <= node <= 255):
        raise ValueError("interface or node")
    counts, issues, ids = Counter(), Counter(), Counter()
    values, stamps = [], []
    latest = None
    for line in raw.splitlines():
        line = line.decode("ascii", errors="replace").strip()
        dropped = DROP.fullmatch(line)
        if dropped:
            issues["socket_drop_notices"] += 1
            counts["reported_socket_drops"] += int(dropped[1])
            if dropped[2] != iface:
                issues["other_interface"] += 1
            continue
        match = LINE.fullmatch(line)
        if not match:
            issues["malformed_lines"] += 1
            continue
        sec, part, dev, key, body, direction = match.groups()
        if dev != iface:
            issues["other_interface"] += 1
            continue
        t = int(sec)*10**9 + int(part.ljust(9, "0"))
        if latest is not None and t < latest:
            issues["backwards_time"] += 1
        latest = t
        counts["records"] += 1
        fid = int(key, 16)
        if direction == "T":
            issues["local_tx"] += 1
        elif not direction:
            issues["direction_unknown"] += 1
        if fid & 0x20000000:
            issues["socketcan_error_records"] += 1
            continue
        if fid > (0x7FF if len(key) == 3 else 0x1FFFFFFF):
            issues["invalid_id"] += 1
            continue
        if body.startswith("#"):
            issues["fd_or_unsupported_format"] += 1
            continue
        if body.startswith("R"):
            issues["remote_request"] += 1
            continue
        if not DATA.fullmatch(body):
            issues["invalid_classic_payload"] += 1
            continue
        ids[key.upper() + "/" + str(len(body)//2)] += 1
        if direction != "R":
            continue
        counts["classic_rx"] += 1
        if node is None:
            continue
        if fid != (0x2900 | node) or len(key) != 8:
            counts["other_rx"] += 1
            continue
        try:
            sample = decode(dict(direction="RX", frame_type="DATA", extended=1,
                                 frame_id=hex(fid), payload_hex=body, dlc=len(body)//2), node)
        except ValueError:
            issues["invalid_v3_status"] += 1
            continue
        if sample["fault_code"]:
            issues["nonzero_drive_fault"] += 1
        if stamps and t == stamps[-1]:
            issues["duplicate_status_stamp"] += 1
        stamps.append(t)
        values.append(sample)
    if counts["classic_rx"] == 0:
        issues["no_direction_confirmed_classic_rx"] += 1
    summary = None
    if node is not None:
        summary = {"valid_status_records": len(stamps)}
        if len(stamps) < 2:
            issues["insufficient_status"] += 1
        if values:
            summary["fault_histogram"] = dict(Counter(s["fault_code"] for s in values))
            summary["observed"] = {
                unit: spread([s[k] for s in values]) for k, unit in (
                    ("position_29", "position_deg"), ("speed_erpm", "speed_ERPM"),
                    ("iq_feedback", "iq_A"), ("board_temp", "board_degC"))}
        if len(stamps) > 1 and not (issues["backwards_time"] or issues["duplicate_status_stamp"]):
            gaps = [(b-a)/1e6 for a, b in zip(stamps, stamps[1:])]
            summary["log_span_s"] = (stamps[-1]-stamps[0])/1e9
            summary["log_rate_Hz"] = len(gaps)/summary["log_span_s"]
            summary["gap_ms"] = {f"p{p}": float(np.percentile(gaps, p)) for p in (50, 95, 99, 100)}
    return dict(scope="offline_inventory_only", sha256=hashlib.sha256(raw).hexdigest(),
                lines=len(raw.splitlines()), counts=dict(counts), classic_id_length=dict(ids),
                issues=dict(issues), v3_servo_node=node, v3_29=summary,
                source_losses=None, source_age_ms=None, host_available_time=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--iface", required=True)
    parser.add_argument("--v3-servo-node", type=lambda v: int(v, 0),
                        help="Only for a verified V3 classic servo configuration")
    args = parser.parse_args()
    if not args.log.is_file():
        parser.error("expected a saved log file")
    try:
        result = analyze(args.log.read_bytes(), args.iface, args.v3_servo_node)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    return 2 if result["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
