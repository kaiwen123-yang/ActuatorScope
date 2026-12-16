"""Synthetic decision invariants plus independent arithmetic on the published summary."""
import unittest

import numpy as np

from .policy import MENUS, RULES, choose, forecasts, policies, reduce_costs, threshold
from .score import TABLES, read


class JointRiskTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        # Exact diagonal subset; the two-stage menu is never a separate prediction pass.
        self.gn = rng.random((16, 49))
        self.signed = rng.random((16, 4, 49))
        self.w = np.full((16, 4), .25)
        self.mean = self.signed.mean(1)

    def test_menu_and_action_symmetry(self):
        c = choose(self.gn, self.mean, self.signed, self.w)
        d = MENUS["D"]
        np.testing.assert_array_equal(c["D"]["new"], d[self.mean[:, d].argmin(1)])
        np.testing.assert_array_equal(c["F"]["new"], self.mean.argmin(1))
        perm = np.array([1, 0, 5, 3, 6, 4, 2])
        ix = (7*perm[:, None]+perm).ravel()
        alt = choose(self.gn[:, ix], self.mean[:, ix], self.signed[:, :, ix], self.w)
        for label in MENUS:
            for key in ("new", "g"):
                np.testing.assert_array_equal(ix[alt[label][key]], c[label][key])

    def test_no_use_of_realized_outcomes_in_actions(self):
        c = choose(self.gn, self.mean, self.signed, self.w)
        a = reduce_costs(c, self.gn)
        b = reduce_costs(c, 1-self.gn)
        q = {m:{r:1.1 for r in RULES} for m in MENUS}
        for x, y in zip(policies(a, q), policies(b, q), strict=True):
            np.testing.assert_array_equal(x[3], y[3])

    def test_parent_order_statistic(self):
        data = np.zeros(1024)
        data[7::8] = np.arange(128)
        mock = {m:{r:data for r in (*RULES, "fixed")} for m in MENUS}
        self.assertEqual(threshold(mock)["F"]["joint"], 116.)
        mock["D"]["joint"] = data[:-8]
        with self.assertRaises(ValueError):
            threshold(mock)

    def test_one_world_and_signed_broadcast(self):
        base = np.zeros((2, 4, 49, 200), dtype="f")
        mod = np.zeros((2, 4, 49, 20), dtype="f")
        mod[:, 0, 1, 0] = 2.
        base[:, 2] = 100.
        w = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype="f")
        ref = np.zeros((2, 200), dtype="f")
        a, b, _, _ = forecasts(base, mod, w, ref)
        np.testing.assert_array_equal(a, 0.)
        np.testing.assert_allclose(b[:, 1], 2/np.sqrt(20))
        self.assertTrue((b[:, 0] == 0).all())

    def test_fixed_anchor_inclusion(self):
        data, q = read(TABLES)
        for split in ("C", "V", "H"):
            a = data[split]["D"]["fixed"].reshape(-1, 8).max(1)
            b = data[split]["F"]["fixed"].reshape(-1, 8).max(1)
            self.assertTrue(np.all(b >= a-1e-12))
            self.assertLessEqual(np.sum(b <= q["D"]["fixed"]), np.sum(a <= q["D"]["fixed"]))

    def test_first_and_second_index(self):
        data, _ = read(TABLES)
        for d in data.values():
            for key in ("g", "new"):
                x = d["D"][key]
                np.testing.assert_array_equal(x//7, x%7)
                self.assertTrue(np.all(d["F"][key]<49))


if __name__ == "__main__":
    unittest.main()
