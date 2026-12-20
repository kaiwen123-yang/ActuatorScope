"""Offline negative controls for the three-run measurement export."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tools.bench.p22d_repeat import index_traces, TYPES, VARIED, SPEEDS


class RepeatExport(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(TYPES), 28)
        self.assertEqual(Counter(TYPES), dict(reset=1, out=12, **{"return": 12},
                                               sweep=1, paired=1, amplitude=1))
        self.assertEqual(Counter(SPEEDS), {40: 4, 50: 4, 70: 4})
        self.assertEqual(Counter(VARIED), {30: 2, 45: 2, 60: 2})

    def test_overlap_with_preflight_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for part in ("start", "later"):
                (root/part).mkdir()
            initial = root/"start/25.json"
            actual = root/"later/25.json"
            initial.write_text(json.dumps({"events": [["pre", 0, "sample"]]}))
            trace = dict(index=25, run=1, kind="sweep", order=25,
                         events=[["target_request", 10, "test"]])
            actual.write_text(json.dumps(trace))
            traces, unused = index_traces(root)
            self.assertEqual(list(traces), [25])
            self.assertEqual(unused, [dict(file="start/25.json", n=1)])
            initial.write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError, "trial keys"):
                index_traces(root)

    def test_mislabel_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)/"data"
            folder.mkdir()
            path = folder/"00.json"
            for data in (dict(index=28, run=1, order=0, kind="reset"),
                         dict(index=0, run=1, order=0, kind="sweep")):
                path.write_text(json.dumps(dict(data, events=[["target_request", 1, "test"]])))
                with self.assertRaisesRegex(ValueError, "trial keys"):
                    index_traces(folder.parent)
            path.write_text(json.dumps(dict(events=[["response", 1, "test"]])))
            with self.assertRaisesRegex(ValueError, "unexpected event"):
                index_traces(folder.parent)
