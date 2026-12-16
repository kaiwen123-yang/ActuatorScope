"""Offline policy invariants and an exact bridge to P11's released numbers."""
import unittest

import numpy as np

from .core import (SEEDS, accept, conformal_scores, quantile, worlds)
from .score import TABLES, read


class DecisionTest(unittest.TestCase):
    def test_critical_switch_and_ties(self):
        h = np.arange(128, dtype=float).repeat(8)
        fb = np.zeros(len(h), int)
        candidate = np.column_stack((np.ones(len(h)), h, np.ones(len(h))))
        # Only the final disputed history of each parent is harmful.
        cost = np.tile([1., 0.], (len(h), 1))
        cost[7::8, 1] = 2.
        scores = conformal_scores(candidate, fb, cost)
        np.testing.assert_array_equal(scores["harm"], np.arange(128))
        cut = {k:quantile(v) for k, v in scores.items()}
        self.assertEqual(cut["harm"], 116.)
        used = accept("harm", candidate, fb, h, 30., cut)
        np.testing.assert_array_equal(used, h > 116)
        self.assertEqual(used[7::8].sum(), 11)
        self.assertEqual(used.sum(), 88)
        with self.assertRaises(ValueError):
            quantile(np.zeros(127))

    def test_agreement_is_not_a_switch(self):
        x = np.ones((16, 3))
        fb = np.ones(16, int)
        for gate in ("raw", "absolute", "lower", "harm"):
            self.assertFalse(accept(gate, x, fb, np.zeros(16), .5,
                                    dict(absolute=0, lower=0, harm=0)).any())

    def test_action_permutation(self):
        g = np.random.default_rng(132)
        y = g.normal(size=(4, 8, 7, 200))
        s = g.random((4, 8))
        r = g.normal(size=(4, 200))
        p = g.permutation(7)
        v = worlds(y, s, r)
        w = worlds(y[:, :, p], s, r)
        np.testing.assert_array_equal(v["fb"], p[w["fb"]])
        for key in ("mean", "track", "gain", "scale", "X"):
            np.testing.assert_allclose(v[key][:, p], w[key], atol=1e-12)
        # The other histories are available only to calibration/scoring.
        y[1:] *= 10
        after = worlds(y, s, r)
        np.testing.assert_array_equal(after["X"][0], v["X"][0])

    def test_backtest(self):
        summary = read(TABLES/"p12_risk_summary.csv")
        old = read(TABLES/"p11_train20000_risk.csv")
        def one(model, rule):
            return next(r for r in summary if r["proposal"] == model and
                        r["split"] == "validation" and r["rule"] == rule and r["task"] == "0")
        for seed in SEEDS:
            for before, after in (("none", "raw"), ("beat_gray", "absolute")):
                a = next(r for r in old if r["model"] == "fork" and r["seed"] == str(seed) and
                         r["policy"] == before)
                b = one(f"fork_{seed}", after)
                for field in ("tracking_mrad", "regret_mrad"):
                    self.assertAlmostEqual(float(a[field]), float(b[field]), places=7)
                if after == "absolute":
                    self.assertEqual(a["accepted"], b["accepted"])
                    self.assertEqual(a["accepted_worse_gray"], b["hurt"])
                    self.assertEqual(a["covered_parents"], b["covered_parents"])
        v = next(r for r in read(TABLES/"p11_world_bank.csv") if r["worlds"] == "8")
        for model, field in (("cost8", "cost_regret_mrad"), ("trajectory8", "trajectory_regret_mrad")):
            self.assertAlmostEqual(float(v[field]), float(one(model, "raw")["regret_mrad"]), places=8)


if __name__ == "__main__":
    unittest.main()
