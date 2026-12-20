"""Offline fixtures for time matching and deduplication."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.bench.p22_availability_score import evaluate
from tools.bench.p22_dynamics import join_logs, trace_row, trial_rows


class Dynamics(unittest.TestCase):
    def test_overlapping_captures(self):
        self.assertEqual(join_logs([1, 2, 3], [2, 3, 4]), ([1, 2, 3, 4], 2))
        self.assertEqual(join_logs([1, 2, 3, 4], [2, 3]), ([1, 2, 3, 4], 2))
        with self.assertRaises(ValueError):
            join_logs([1, 2, 3], [2, 4])

    def test_no_guessing(self):
        event = ("pre", 110, "68290080080000000000000000002000")
        self.assertEqual(trace_row(event), ("R", "00002968", "0000000000002000"))
        with self.assertRaises(ValueError):
            trace_row(("pre", 1, "68290000080000000000000000002000"))
        with self.assertRaises(ValueError):
            trial_rows([], 2, {"events": [("target_request", 2, "")]}, 1, "test")

    def test_clock_and_17ms(self):
        with tempfile.TemporaryDirectory() as x:
            folder = Path(x)
            path = folder/"available.csv"
            rows = []
            with path.open("w", encoding="ascii", newline="") as w:
                c = csv.writer(w)
                c.writerow("kernel_realtime_ns available_mono_ns realtime_ns after_clock_mono_ns "
                           "socket_drop_report flags raw_frame_hex".split())
                for i in range(25):
                    k = 1700000000000000000+i*20000000
                    t = 150000+i*20000000
                    c.writerow([k, t, k+2000, t+500, "", 0,
                                struct.pack("<IB3x8s", 0x80002968, 8, bytes(8)).hex()])
                    rows.append(f"(1700000000.{i*20000:06}) can1 00002968#0000000000000000 R")
            (folder/"receipt.json").write_text(json.dumps(dict(rows=25, iface="can1",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
            raw = "\n".join(rows).encode()
            result = evaluate(folder, raw, 104)
            self.assertEqual(result["one_to_one"], 25)
            self.assertEqual(result["status_in_prior_240ms"], {12: 13})
            self.assertEqual(result["new_status_within_17ms_of_rx"], {0: 24})
            self.assertEqual(evaluate(folder, raw.replace(b" R", b" T"), 104)["one_to_one"], 0)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                evaluate(folder, raw, 104)
