"""Causality and isolation tests for frozen-encoder adaptation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.fork.model import ForkFormer
from .transfer import VARIANTS, digest, history, verified
from .transfer_score import arx_predict, axis_prediction, design


class ReadoutTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(1000, dtype=np.int64)*4_000_000
        self.q = np.random.default_rng(1).normal(size=(len(self.t), 3))
        self.u = np.random.default_rng(2).normal(size=(len(self.t), 3))
        self.cuts = np.arange(50, 950, 50)

    def test_held_samples_and_truncation(self):
        a = history(self.t, self.q, self.u, self.cuts)
        self.assertEqual(a.shape, (18, 3, 120, 8))
        self.assertTrue((a[..., 5:] == 0).all())
        self.assertTrue(((a[..., 4] == 0).sum(2) == 31).all())
        for i, cut in enumerate(self.cuts):
            past = slice(0, cut+1)
            b = history(self.t[past], self.q[past], self.u[past], self.cuts[i:i+1])
            np.testing.assert_array_equal(a[i], b[0])

    def test_hidden_future_and_other_axis(self):
        cut = self.cuts[:1]
        a = history(self.t, self.q, self.u, cut)
        self.q[cut[0]+1:] += 100
        self.u[cut[0]+1:] *= -1
        self.q[:, 1:] = 0
        b = history(self.t, self.q, self.u, cut)
        for name in VARIANTS:
            torch.manual_seed(5101)
            model = ForkFormer(name).eval()
            with torch.no_grad():
                z = [model.encode(torch.tensor(x[:, 0]), torch.zeros(len(x), 80))[0] for x in (a, b)]
            torch.testing.assert_close(z[0], z[1], rtol=0, atol=0)

    def test_validation_values_cannot_refit(self):
        a = history(self.t, self.q, self.u, self.cuts)
        diff, arx, _ = design(a)
        y = np.random.default_rng(3).normal(size=(len(a), 3, 10))
        fit, val = np.arange(12), np.arange(12, len(a))
        y_new = y.copy()
        y_new[val] += 300
        for x, fn in ((diff, {}), (arx, {"func": arx_predict})):
            before = axis_prediction(x, y, fit, val, **fn)
            z = x.copy()
            z[val[1:]] += 70
            after = axis_prediction(z, y_new, fit, val, **fn)
            np.testing.assert_array_equal(before[0], after[0])
            y_another = y.copy()
            y_another[:, 1:] -= 20
            independent = axis_prediction(x, y_another, fit, val, **fn)
            np.testing.assert_array_equal(before[:, 0], independent[:, 0])

    def test_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "feature"
            path.write_bytes(b"pass")
            valid = dict(status="done", exit=0, files={"feature": digest(path)})
            self.assertTrue(verified(directory, valid))
            self.assertFalse(verified(directory, valid | {"exit": 1}))
            path.write_bytes(b"corrupt")
            self.assertFalse(verified(directory, valid))


if __name__ == "__main__":
    unittest.main()
