"""Passive AS-P11 bench imports. No CAN, SDK, serial or actuator dependency.

Use python -B -m tools.bench.replay --help at repository root.
Times are seconds. Adapter timing and device sample timing are different clocks.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: "NA" if v is None else format(v, ".10g")
                        if isinstance(v, (float, np.floating)) else v for k, v in row.items()})


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class Alignment:
    slope: float
    offset: float
    worst_s: float
    count: int

    def host(self, source):
        return self.slope * source + self.offset


def align(pulses, limit_s, cutoff=np.inf):
    """Fit one continuous segment. Only triggers already visible by cutoff may enter."""
    seen = [p for p in pulses if float(p["t_available"]) <= cutoff]
    n = len(seen)
    check(n >= 4 and len({str(p["sync_event"]) for p in seen}) == n, "sync keys")
    check(len({p["clock_id"] for p in seen}) == 1, "clock domain")
    x, y, available = np.array([[p[k] for k in ("local_s", "host_s", "t_available")]
                                for p in seen], dtype=float).T
    check(np.all(np.isfinite([x, y, available])) and (available >= y).all()
          and (np.diff(x) > 0).all() and (np.diff(y) > 0).all(), "clock reset or invalid event")
    centered = x - x.mean()
    gain = (centered @ (y - y.mean())) / (centered @ centered)
    offset = y.mean() - gain * x.mean()
    error = np.abs(x * gain + offset - y).max()
    check(error <= limit_s, "clock residual")
    return Alignment(gain, offset, error, n)


def decode(row, node, order_2a=None):
    """Only decode one drive's RX data. Samples from 0x29 and 0x2A stay distinct."""
    check(row["direction"] == "RX" and str(row["extended"]) == "1"
          and row["frame_type"] == "DATA", "non-feedback")
    fid = int(str(row["frame_id"]), 0)
    check(0 <= fid < (1 << 29) and fid & 255 == node, "identity")
    data = bytes.fromhex(row["payload_hex"])
    check(len(data) == int(row["dlc"]), "dlc")
    fn = fid >> 8
    if fn == 0x29:
        check(len(data) == 8, "0x29 length")
        a, v, i, t, fault = struct.unpack(">hhhbB", data)
        check(max(abs(a), abs(v)) <= 32000 and abs(i) <= 6000 and t >= -20, "V3 field range")
        return dict(position_29=a / 10, speed_erpm=v * 10, iq_feedback=i / 100,
                    board_temp=t, fault_code=fault)
    if fn == 0x2A:
        check(len(data) in (4, 8) and order_2a in ("big", "little"), "0x2A contract unknown")
        return dict(position_2a=int.from_bytes(data[:4], order_2a, signed=True) / 100)
    raise ValueError("unsupported function")


def history(rows, node, cutoff, order_2a=None, rad_per_deg=None, adapter=None):
    """Replay available records. No source time/sequence for this servo protocol."""
    check(0 <= node <= 255 and np.isfinite(cutoff), "node or cutoff")
    check(rad_per_deg is None or (np.isfinite(rad_per_deg) and rad_per_deg != 0), "angle mapping")
    if adapter is not None:
        check(len(adapter) > 0, "missing clock pulses")
        adapter_id = adapter[0]["clock_id"]
        adapter = align(adapter, .0005, cutoff)
    events, rejected, last, previous = [], Counter(), {}, -np.inf
    for r in rows:
        t = float(r["t_available"])
        check(np.isfinite(t), "unusable receipt time")
        if t > cutoff:
            continue
        check(t >= previous, "nonmonotone receipt")
        previous = t
        try:
            decoded = decode(r, node, order_2a)
        except (KeyError, TypeError, ValueError) as e:
            rejected[str(e)] += 1
            continue
        kind = "position_29" if "position_29" in decoded else "position_2a"
        rx = None if r["t_rx"] in ("", "NA", None) else float(r["t_rx"])
        lag = None
        if rx is not None and adapter is not None:
            check(r["clock_id"] == adapter_id, "incorrect adapter clock")
            lag = t - adapter.host(rx)
            check(lag >= -adapter.worst_s, "adapter lag inconsistent")
        overflow = None if r["buffer_overrun"] in ("", "NA", None) else int(r["buffer_overrun"])
        check(overflow is None or overflow >= 0, "overrun count")
        q, v = None, None
        if rad_per_deg is not None:
            q = decoded[kind] * rad_per_deg
            if kind in last and t > last[kind][0]:
                v = (q - last[kind][1]) / (t - last[kind][0])
            last[kind] = t, q
        events.append(dict(**decoded, t_available=t, t_rx=rx, receive_age=cutoff-t,
                           adapter_to_host_s=lag, buffer_overrun=overflow, q_feedback=q,
                           v_backward=v, source_age=None, source_seq=None, t_source=None,
                           is_repeat=None))
    return events, rejected


def summary(events, kind):
    selected = [s for s in events if kind in s]
    t = np.array([e["t_available"] for e in selected])
    dt = np.diff(t) * 1e3
    lag = [e["adapter_to_host_s"] * 1e6 for e in selected if e["adapter_to_host_s"] is not None]
    over = [e["buffer_overrun"] for e in selected if e["buffer_overrun"] is not None]
    span = t[-1] - t[0] if t.size else None
    return dict(channel=kind, frames=len(selected), duration_s=span,
                arrival_Hz=len(dt)/span if span else None,
                **{f"p{p}_gap_ms": np.percentile(dt, p) if dt.size else None for p in (50, 95, 99, 100)},
                p99_adapter_to_host_us=np.percentile(lag, 99) if lag else None,
                overrun_max=max(over, default=None), losses=None, source_repeats=None,
                fault_frames=sum(bool(e["fault_code"]) for e in selected) if kind == "position_29" else None)


def demo(out):
    raw = read_csv(ROOT/"experiments/phase1/bench_channels.csv")
    check(len(raw) == len({r["field"] for r in raw}) == 42, "channels")
    # Do not fill measurement frequency, firmware, filtering or effective resolution on speculation.
    coverage = {"position_29", "iq_feedback", "speed_erpm", "fault_code", "board_temp"}
    na = {"source_age", "t_source", "source_seq", "is_repeat"}
    capabilities = []
    for r in raw:
        k = r["field"]
        route = ("V3_29_decode" if k in coverage else "2A_endian_required" if k == "position_2a"
                 else "absent_29" if k in na else "needs_reference" if k in
                 ("q_load_ref", "tau_shaft_ref", "t_ref_angle", "t_ref_torque")
                 else "needs_coordinate" if k in ("q_feedback", "v_backward")
                 else "rx_age" if k == "receive_age" else "unverified_log_field")
        capabilities.append(dict(field=k, offline_route=route, device_verified="no",
                                 measured_Hz=None, measured_resolution=None, measured_delay=None))
    write_table(out/"p11_bench_channels.csv", capabilities)
    rng = np.random.default_rng(311216)
    rate, shift = 1.000073, .013
    pulses = [dict(sync_event=i, clock_id="adapter", local_s=(t-shift)/rate,
                   host_s=t+rng.uniform(-2e-5, 2e-5), t_available=t+.001)
              for i, t in enumerate(np.arange(0., 12., .25))]
    boundary = 10.
    clock = align(pulses, .0005, boundary)
    check(clock.count == 40 and abs(clock.slope - rate) < 5e-6, "synchronization")
    stream = []
    for k in range(10001):
        rx = (k*.001-shift)/rate
        # Synthetic feedback bytes only. No TX definition, SDK, socket or device.
        q = round(700*np.sin(k*.003))
        b = struct.pack(">hhhbB", q, -9, 120, -1, int(k == 7100))
        e = dict(direction="RX", frame_id="0x2907", extended=1, frame_type="DATA", clock_id="adapter",
                 payload_hex=b.hex(), dlc=8, t_rx=rx, buffer_overrun=int(k >= 9400),
                 t_available=k*.001 + rng.uniform(.0001, .0003))
        stream.append(e)
        if k % 10 == 0:
            stream.append(dict(e, frame_id="0x2A07", dlc=4,
                               payload_hex=struct.pack(">i", q*10).hex()))
    invalid = [dict(stream[0], **x) for x in (
        {"extended": 0}, {"frame_id": "0x2908"}, {"frame_id": "0x2c07"},
        {"direction": "TX"}, {"frame_type": "RTR"}, {"dlc": 7}, {"payload_hex": "00", "dlc": 1},
        {"payload_hex": "7fff000000000000"})]
    accepted, bad = history(invalid+stream, 7, boundary, "big", np.pi/180, pulses)
    check(sum(bad.values()) == len(invalid) and len(accepted) == 11000, "RX filter")
    check(accepted[0]["board_temp"] == -1 and accepted[0]["iq_feedback"] == 1.2
          and accepted[0]["speed_erpm"] == -90 and accepted[0]["v_backward"] is None
          and accepted[1]["v_backward"] is None and accepted[2]["v_backward"] is not None,
          "units and separate velocity streams")
    check(decode(dict(stream[1], payload_hex="ffffff9c"), 7, "big")["position_2a"] == -1, "signed 2A")
    check(all(e["source_age"] is None and e["is_repeat"] is None for e in accepted),
          "source metadata")
    strict, ignored = history(stream[:2], 7, boundary)
    check(len(strict) == len(ignored) == 1 and strict[0]["q_feedback"] is None, "unknown coordinate")
    changed = stream[:-2]+[dict(s, payload_hex="NA") for s in stream[-2:]]
    late_pulses = pulses[:40]+[dict(s, host_s=-1) for s in pulses[40:]]
    check(history(changed, 7, boundary, "big", np.pi/180, late_pulses)[0] == accepted,
          "cutoff invariance")
    try:
        align(pulses[:5]+[dict(pulses[5], host_s=1.24)], .0005)
    except ValueError as e:
        check(str(e) == "clock residual", "bad trigger reason")
    else:
        raise AssertionError("bad trigger accepted")
    rows = [dict(scope="synthetic", **summary(accepted, kind), cutoff_s=boundary,
                 drift_ppm=(clock.slope-1)*1e6, sync_n=clock.count, worst_sync_us=clock.worst_s*1e6,
                 invalid_rejected_total=sum(bad.values())) for kind in ("position_29", "position_2a")]
    write_table(out/"p11_bench_replay.csv", rows)
    print(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"local/p11/interfaces")
    p.add_argument("--rx", type=Path, help="offline CSV, outputs anonymous summary to console only")
    p.add_argument("--sync", type=Path)
    p.add_argument("--node", type=int)
    p.add_argument("--cutoff", type=float)
    p.add_argument("--order-2a", choices=["big", "little"])
    p.add_argument("--rad-per-deg", type=float, help="omit when feedback side is unknown")
    args = p.parse_args()
    if args.rx:
        if args.node is None or args.cutoff is None:
            p.error("Specify --node and --cutoff for recorded data")
        data, errors = history(read_csv(args.rx), args.node, args.cutoff, args.order_2a,
                               args.rad_per_deg, read_csv(args.sync) if args.sync else None)
        print("rejected", sum(errors.values()))
        for field in ("position_29", "position_2a"):
            print(summary(data, field))
    else:
        demo(args.out)
