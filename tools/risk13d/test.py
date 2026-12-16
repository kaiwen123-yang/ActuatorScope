"""Offline checks for one-slot diversity and the proposal/selection distinction."""
import unittest
import numpy as np

from .decision import actions, calibrate, novel, suggestions
from .score import support


class IndependentProposal(unittest.TestCase):
    def setUp(self):
        n = 1024
        scores = np.tile(np.array([3., 1., 2., 4., 5., 6., 7.]), (n, 1))
        self.d = {name:scores.copy() for name in ("kernel", "direct", "prior", "fused")}
        self.d.update({name:np.zeros(n, int) for name in ("gn", "first", "cost8")})
        self.d["vote"] = np.tile([21, 0, 0, 0, 0, 0, 0], (n, 1))

    def test_exhausted_menu(self):
        self.d["vote"][:]=3
        self.d["gn"][:]=4
        s = suggestions(self.d)
        self.assertTrue((s["direct"]==1).all())
        self.assertTrue((s["direct_novel"]==4).all())

    def test_uniform_exact(self):
        cost = np.tile([3., 1., 1., 2., 4., 5., 6.], (1024, 1))
        e = cost-cost.min(1, keepdims=True)
        _, _, missing, _, probabilities = support(self.d, e)
        self.assertTrue(missing.all())
        np.testing.assert_allclose(((e==0)*probabilities).sum(1), 2/6)

    def test_action_relabelling(self):
        p = np.array([5, 1, 2, 4, 3, 0, 6])
        before = novel(self.d["direct"], self.d["vote"], self.d["gn"])
        after = novel(self.d["direct"][:, p], self.d["vote"][:, p], np.argsort(p)[self.d["gn"]])
        np.testing.assert_array_equal(before, p[after])

    def test_no_label_in_proposal(self):
        before = suggestions(self.d)
        self.d["future_cost"] = np.full((1024, 7), 1e6)
        self.d["fused"] = -self.d["fused"]
        self.d["prior"] = -self.d["prior"]
        self.d["vote"][:, 2] = 1
        self.d["vote"][:, 0] -= 1
        np.testing.assert_array_equal(before["direct"], suggestions(self.d)["direct"])

    def test_harm_tie_rejected(self):
        truth = np.tile([0., 1., 2., 3., 4., 5., 6.], (1024, 1))
        thresholds = calibrate(self.d, truth)
        result = {k:a for k, a, _, _ in actions(self.d, thresholds)}
        self.assertTrue((result["direct_novel_rank"] == 1).all())
        self.assertTrue((result["direct_novel_harm"] == 0).all())
        with self.assertRaises(ValueError):
            calibrate(self.d, truth[:-8])


if __name__ == "__main__":
    unittest.main()
