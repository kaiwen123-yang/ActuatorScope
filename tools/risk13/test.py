"""Synthetic causality, action equivariance and simultaneous calibration tests."""
import unittest

import numpy as np

from .evidence import arx
from .model import VARIANTS, controls, design, quantiles
from .policy import masks, policies


class TestConditionalRisk(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(30)
        self.x = dict(cost=g.random((16, 21, 7)), score=g.random((16, 21)), branch=g.random((16, 21, 7)),
                      arx=g.random((16, 9)), gain=np.zeros((16, 7)))

    def test_no_validation_target_or_sibling_information(self):
        self.x["truth"] = np.zeros((16, 7))
        self.x["firmware"] = np.zeros(16)
        before = design(self.x, "full")[0][0]
        self.x["truth"] += 500.
        self.x["firmware"] += 1
        self.x["arx"][1:] *= 2.
        self.x["cost"][1:] += 1
        np.testing.assert_array_equal(design(self.x, "full")[0][0], before)

    def test_candidate_permutation(self):
        order = np.array([6, 2, 4, 1, 0, 3, 5])
        x = self.x
        y = {k:(v[..., order] if k in ("gain", "cost", "branch") else v) for k, v in x.items()}
        for model in VARIANTS:
            for a, b in zip(design(x, model), design(y, model), strict=True):
                np.testing.assert_allclose(a[:, order], b)
        for key, val in controls(x, .5).items():
            new = controls(y, .5)[key]
            if key not in ("V", "anchor"):
                np.testing.assert_array_equal(order[new], val)

    def test_ablation(self):
        before = design(self.x, "no_D9")
        self.x["cost"][:, 12:] += 5
        self.x["score"][:, 12:] *= 4
        self.x["branch"][:, 12:] += 20
        for a, b in zip(before, design(self.x, "no_D9"), strict=True):
            np.testing.assert_array_equal(a, b)
        before = design(self.x, "no_ARX")[0]
        self.x["arx"] += 3
        np.testing.assert_array_equal(before, design(self.x, "no_ARX")[0])

    def test_arx_separation(self):
        h = np.zeros((3, 240, 8))
        before = arx(h)
        h[:, 200:, 1] = .01
        after = arx(h)
        np.testing.assert_allclose(after[:, 0], 10.)
        np.testing.assert_array_equal(before[:, 7], after[:, 7])
        h[:, 200:, 4] = 1
        np.testing.assert_array_equal(before[:, 0], arx(h)[:, 0])

    def test_one_outlier_per_parent_even_if_different_action(self):
        j = np.zeros((1024, 7))
        j[7::8, 6] = np.arange(128)
        p = {}
        for name in VARIANTS:
            p[name+"_point"] = np.zeros_like(j)
            p[name+"_scale"] = np.ones_like(j)
        self.assertEqual(quantiles(p, j), {name:116. for name in VARIANTS})
        with self.assertRaises(ValueError):
            quantiles(p, j[:-1])

    def test_acceptance_and_common_miss(self):
        p = controls(self.x, .5)
        p["gain"] = self.x["gain"]
        p["world_choice"] = np.zeros((16, 21), dtype=int)
        for name in VARIANTS:
            p[name+"_point"] = np.zeros((16, 7))
            p[name+"_scale"] = np.full((16, 7), 5.)
            p[name+"_scale"][8:] += .01
        y = np.tile(np.arange(7)[::-1], (16, 1))
        self.assertTrue(masks(p, y)["no_best21"].all())
        for key, action, proposed, accepted, upper in policies(p, {k:1. for k in VARIANTS}):
            if key.endswith("_gate_GN4"):
                self.assertEqual(accepted.sum(), 8)
                np.testing.assert_array_equal(action[8:], p["GN4"][8:])


if __name__ == "__main__":
    unittest.main()
