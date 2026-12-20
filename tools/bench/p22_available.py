"""Linux aarch64, passive SocketCAN timestamps. No CAN TX, interface changes or motor commands."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import time

# Linux arm64 LP64 user ABI, including Python 3.10 which lacks some symbols.
STAMP = getattr(socket, "SO_TIMESTAMPNS", 35)
OVFL = getattr(socket, "SO_RXQ_OVFL", 40)


def ancillary(items):
    stamp = dropped = None
    for level, code, data in items:
        if level == socket.SOL_SOCKET and code == STAMP:
            s, ns = struct.unpack("=qq", data)
            if not 0 <= ns < 10**9:
                raise ValueError("timestamp")
            stamp = 10**9*s+ns
        if level == socket.SOL_SOCKET and code == OVFL:
            dropped, = struct.unpack("=I", data)
    return stamp, dropped


def receive(where, iface, seconds):
    if struct.calcsize("l") != 8 or not 0 < seconds <= 120:
        raise ValueError("Linux LP64 and a finite 0–120 second window required")
    where.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = where/"available.csv"
    with path.open("x", newline="", encoding="ascii") as out, \
            socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        dest = csv.writer(out, lineterminator="\n")
        dest.writerow(["kernel_realtime_ns", "available_mono_ns", "realtime_ns",
                       "after_clock_mono_ns", "socket_drop_report", "flags", "raw_frame_hex"])
        bus.setsockopt(socket.SOL_SOCKET, STAMP, 1)
        bus.setsockopt(socket.SOL_SOCKET, OVFL, 1)
        bus.bind((iface,))
        bus.settimeout(.20)
        count = 0
        start = time.monotonic_ns()
        while time.monotonic_ns()-start < seconds*10**9 and count < 100000:
            try:
                data, items, flags, _ = bus.recvmsg(72, 256)
            except socket.timeout:
                continue
            available = time.monotonic_ns()
            wall = time.time_ns()
            after = time.monotonic_ns()
            stamp, dropped = ancillary(items)
            dest.writerow([stamp, available, wall, after, dropped, flags, data.hex()])
            count += 1
            if count % 50 == 0:
                out.flush()
        end = time.monotonic_ns()
    summary = dict(rows=count, start_mono_ns=start, end_mono_ns=end, iface=iface,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (where/"receipt.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="ascii")
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--iface", required=True)
    p.add_argument("--seconds", type=int, required=True)
    a = p.parse_args()
    print(json.dumps(receive(a.destination, a.iface, a.seconds)))
