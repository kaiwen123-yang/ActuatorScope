"""Offline synthetic tests for the 50 Hz event index."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.bench.p22_events import export, records


def frame(ms, payload="0000000000002000", key="00002968", direction="R"):
    return f"({10+ms//1000}.{ms%1000:03}000) can1 {key}#{payload} {direction}\n".encode()


def index(*entries):
    return list(records(entries, "can1", 104))


STOP = frame(1, "", "00000F68", "T")
ACK = "0000000000002077"


class Index(unittest.TestCase):
    def test_disable(self):
        rows = index(frame(0), STOP, frame(20, ACK), frame(40))
        self.assertEqual([r["kind"] for r in rows], ["status", "disable_tx", "disable_reply", "status"])
        self.assertEqual(rows[2]["reply_ms"], 19)
        self.assertFalse(any(r.get("position_changed") or r.get("speed_nonzero") for r in rows))

    def test_unmatched(self):
        for entries in [(frame(20, ACK),), (STOP, frame(80, ACK)), (STOP, frame(20), frame(40, ACK)),
                        (STOP, frame(2, key="00002969"), frame(20, ACK)),
                        (frame(1, "", "00000F68", "R"), frame(20, ACK)),
                        (STOP, frame(20, "0000000000002002")), (STOP, frame(0, ACK))]:
            self.assertEqual(index(*entries)[-1]["kind"], "nonzero_status")

    def test_separate_channels(self):
        rows = index(frame(0), frame(20, "0000000000012000"), frame(40, "0001FFFF00002000"))
        self.assertEqual(rows[1]["iq_nonzero"], 1)
        self.assertFalse(rows[1]["position_changed"] or rows[1]["speed_nonzero"])
        self.assertEqual(rows[2]["speed_erpm"], -10)
        self.assertEqual(rows[2]["position_changed"], 1)
        self.assertEqual(rows[2]["position_29"], .1)

    def test_discontinuities(self):
        rows = index(frame(0), frame(90, "0001000000002000"), frame(80), b"bad\n",
                     frame(120, "00"), frame(140, key="00002969"), frame(160, direction="T"))
        self.assertEqual(rows[1]["break_50hz"], 1)
        self.assertEqual(rows[2]["clock_reversed"], 1)
        self.assertEqual([r["kind"] for r in rows[3:]], ["unparsed", "bad_status", "other", "other_tx"])
        self.assertFalse(any(r.get("position_changed") for r in rows))

    def test_overlapping_context_and_partial(self):
        raw = b"".join(frame(20*i, "0000000100002000" if i in [30, 35] else "0000000000002000")
                       for i in range(80))
        with TemporaryDirectory() as td:
            src, dst = Path(td)/"log", Path(td)/"out"
            src.write_bytes(raw+b"(11")
            result = export(src, dst, "can1", 104)
            self.assertEqual(result["sha256_complete_lines"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["counts"]["partial_tail"], 1)
            self.assertEqual(result["counts"]["kinematic_rows"], 2)
            with (dst/"events.csv").open() as inp:
                self.assertEqual([int(r["line"]) for r in csv.DictReader(inp)], list(range(6, 62)))
            with self.assertRaises(FileExistsError):
                export(src, dst, "can1", 104)
