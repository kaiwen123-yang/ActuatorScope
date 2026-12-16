"""Data permissions and paired group tests for the AS-P11IT arm adapter. CPU only."""
import unittest

import numpy as np
import torch

from tools.piper.transfer import SEEDS, arm_rx, calibrate, make_schedule


class Permissions(unittest.TestCase):
    def test_only_anchor(self):
        train = np.flatnonzero(np.arange(384) % 12 < 6)
        rng = np.random.default_rng(111217)
        predictions = rng.normal(0, .03, (384, 3, 7, 10, 6))
        truth = torch.from_numpy(rng.normal(size=(384, 3, 6, 7, 10)))
        fitted = calibrate(predictions, (None, None, truth), train)
        narrow = torch.full_like(truth, torch.nan)
        narrow[train[:8], :, :, 0] = truth[train[:8], :, :, 0]
        self.assertEqual(int(torch.isfinite(narrow).sum()), 24*6*10)
        result = calibrate(predictions, (None, None, narrow), train)
        np.testing.assert_array_equal(fitted, result)
        self.assertTrue(np.isfinite(result).all())

    def test_separate_groups(self):
        arm = np.flatnonzero(np.arange(384) % 12 < 6)
        for seed in SEEDS:
            for ids, contexts, axes in [(arm, 3, 6), (np.arange(384), 8, 1)]:
                batches = make_schedule(seed, ids, contexts, axes, 2500)
                pid = batches//(contexts*axes)
                self.assertTrue(np.isin(pid, ids).all())
                self.assertTrue(all(len(np.unique(row)) == 32 for row in pid))
                first_pass = batches[:len(ids)*contexts//32]
                self.assertEqual(len(np.unique(first_pass)), len(ids)*contexts*axes)

    def test_time_and_order(self):
        data = dict(received=np.arange(3*120*6).reshape(1, 3, 120, 6),
                    sent=np.arange(3*600*6).reshape(1, 3, 600, 6))
        rx = arm_rx(data)
        fresh = rx[:, 4::5]
        self.assertEqual(fresh.shape, (18, 24, 8))
        self.assertTrue((fresh[..., 4] == 0).all() and (fresh[..., 3] == .002).all())
        np.testing.assert_array_equal(fresh[..., 1].reshape(3, 6, 24).transpose(0, 2, 1),
                                      data["received"][0, :, -24:])
        np.testing.assert_array_equal(rx[..., 0].reshape(3, 6, 120).transpose(0, 2, 1),
                                      data["sent"][0, :, -120:])


if __name__ == "__main__":
    unittest.main()
