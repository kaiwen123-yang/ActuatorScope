"""Minimal synthetic invariants for the public panel. No downloads or model weights."""
import unittest
from dataclasses import replace

import numpy as np

from .panel import make, regress, update
from .records import Record


class PanelTest(unittest.TestCase):
    @staticmethod
    def record():
        t = np.arange(1000) / 500
        x = np.column_stack((np.sin(15*t), np.cos(11*t)))
        return Record("synthetic", "test", t, x, x**2, x*3, "test")

    def test_prefix(self):
        r = self.record()
        a = make(r)
        changed = np.where(r.t[:, None] > .16, 1.e5, 0.)
        b = make(replace(r, q=r.q+changed, u=r.u-changed, aux=r.aux+changed))
        for field in ("seq", "velocity"):
            np.testing.assert_array_equal(getattr(a, field)[0], getattr(b, field)[0])
        require_change = np.max(abs(a.y[0]-b.y[0]))
        self.assertGreater(require_change, 0)
        f = regress([a], [a], "full", "future_u")
        for h in range(1, 10):
            delta = np.zeros_like(a.future_u)
            delta[:, h:] = 300.
            v = regress([a], [replace(a, future_u=a.future_u+delta)], "full", "future_u")
            np.testing.assert_array_equal(f[:, :h], v[:, :h])

    def test_feedback(self):
        a = make(self.record())
        pred = a.y*.7
        base = update([a], pred)
        for h in range(len(pred)):
            y = a.realized.copy()
            y[h:] *= -1
            q = update([replace(a, realized=y)], pred)
            np.testing.assert_array_equal(q[:h+1], base[:h+1])
        double = update([a, a], np.concatenate([pred, pred]))
        np.testing.assert_array_equal(double[len(pred):], base)

    def test_packet_ties(self):
        a = self.record()
        ix = np.repeat(np.arange(len(a.t)), 2)
        b = make(replace(a, t=a.t[ix], q=a.q[ix], u=a.u[ix], aux=a.aux[ix]))
        np.testing.assert_array_equal(make(a).seq, b.seq)
        self.assertEqual(b.audit["ties"], len(a.t))
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            make(replace(a, t=a.t[::-1]))


if __name__ == "__main__":
    unittest.main()
