"""Synthetic logs only. Run python -B -m unittest tools.bench.p22_static_test."""
import csv
import json
import unittest

from tools.bench.p22_static import analyze
from tools.bench.replay import ROOT


A = b"(1700000000.001000)  can1 00002905#FFF6FFFE00641F00 R\n"
B = b"(1700000000.003000)  can1 00002905#FFF6FFFEFF9C1F00 R\n"


class StaticLog(unittest.TestCase):
    def test_passive_inventory_does_not_guess(self):
        result = analyze(A+B, "can1")
        self.assertEqual(result["classic_id_length"], {"00002905/8": 2})
        self.assertIsNone(result["v3_29"])
        self.assertIsNone(result["source_losses"])
        self.assertFalse(result["issues"])

    def test_verified_status(self):
        result = analyze(A+B, "can1", 5)
        self.assertFalse(result["issues"])
        stats = result["v3_29"]
        self.assertEqual(stats["log_rate_Hz"], 500)
        self.assertEqual(stats["gap_ms"]["p99"], 2)
        self.assertEqual(stats["observed"]["iq_A"]["peak_to_peak"], 2)
        self.assertEqual(stats["observed"]["position_deg"]["median"], -1)
        self.assertEqual(stats["observed"]["speed_ERPM"]["median"], -20)
        self.assertEqual(stats["observed"]["board_degC"]["median"], 31)

    def test_quiet_wrong_interface_and_unknown_direction(self):
        for log in (b"", A.replace(b" R", b""), A.replace(b" R", b" T"),
                    A.replace(b"can1", b"can2"), A.replace(b"2905", b"2906")):
            result = analyze(log, "can1", 5)
            self.assertIn("insufficient_status", result["issues"])
            self.assertEqual(result["v3_29"]["valid_status_records"], 0)

    def test_unordered_timestamps(self):
        for log, issue in [(A+A, "duplicate_status_stamp"), (B+A, "backwards_time")]:
            result = analyze(log, "can1", 5)
            self.assertIn(issue, result["issues"])
            self.assertNotIn("log_rate_Hz", result["v3_29"])

    def test_drop_errors_fault_and_bad_fields(self):
        prefix = b"(1700000000.001001) can1 "
        raw = (A + b"DROPCOUNT: dropped 2 CAN frames on 'can1' socket (total drops 2)\n"
               + prefix + b"20000020#0000000000000000 R\n"
               + prefix + b"00002905#00 R\n" + prefix + b"00002905##100 R\n"
               + prefix + b"017#R R\n" + prefix + b"018#F R\n" + b"junk\n"
               + B.replace(b"1F00", b"1F04"))
        result = analyze(raw, "can1", 5)
        self.assertEqual(result["counts"]["reported_socket_drops"], 2)
        self.assertEqual(result["v3_29"]["fault_histogram"], {0: 1, 4: 1})
        self.assertEqual(set(result["issues"]), {"socket_drop_notices", "socketcan_error_records",
                         "invalid_v3_status", "fd_or_unsupported_format", "remote_request",
                         "invalid_classic_payload", "malformed_lines", "nonzero_drive_fault"})

    def test_blank_templates(self):
        folder = ROOT / "experiments/phase1"
        meta = json.loads((folder/"p22_bench_session.json").read_text(encoding="utf8"))
        self.assertEqual(meta["outcome"], "not_run")
        self.assertIsNone(meta["node_id"])
        with (folder/"p22_bench_events.csv").open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertIn("run_id", reader.fieldnames)
            self.assertEqual(len(reader.fieldnames), len(set(reader.fieldnames)))
            self.assertEqual(list(reader), [])
