"""Offline tests of the gate and previously disclosed development experiment."""
import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .gate import RESULTS, calibrate, decisions, features, fit_both, pick, scores


class GateTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(14121676)
        self.task = self.rng.integers(0,4,1024)
        self.gn = self.rng.integers(0,49,1024)
        self.bill = self.rng.random((1024,49)).astype("f")
        self.weights = self.rng.normal(size=(2,244))

    def test_rowwise(self):
        order = self.rng.permutation(1024)
        a = features(self.gn,self.bill,self.task)
        b = features(self.gn[order],self.bill[order],self.task[order])
        for first,second in zip(a,b,strict=True):
            np.testing.assert_array_equal(first[order], second)
        original = self.bill.copy()
        original[1:] *= 100
        np.testing.assert_array_equal(a[-1][0],features(self.gn,original,self.task)[-1][0])

    def test_near_tie(self):
        bill = np.ones((4,49))
        bill[:,1]=0.
        bill[:,0]=[0., .049, .05, .051]
        gn = np.zeros(4,dtype=int)
        weights = np.zeros((2,244))
        weights[:,-1] = 1.
        q = dict(guard=0.,relative=0.,strict=0.,old_recal=0.)
        result = decisions(gn,gn,bill,gn,weights,q)
        np.testing.assert_array_equal(result["guard"],[0,0,0,1])
        q["guard"] = 1.
        np.testing.assert_array_equal(decisions(gn,gn,bill,gn,weights,q)["guard"],gn)

    def test_parent_maximum(self):
        weights = np.zeros((2,244))
        weights[:,-1] = 1.
        g = np.zeros(1024,dtype=int)
        pred = np.ones((1024,49))
        pred[:,1] = 0.
        y = np.zeros_like(pred)
        y[:88,1] = 2.
        self.assertEqual(calibrate(g,pred,y,g,weights)["guard"],0.)
        y[88,1] = 2.
        self.assertEqual(calibrate(g,pred,y,g,weights)["guard"],1.)
        # Keeping already-high regret unchanged is a strict failure, not a new one.
        y[:,:2]=7.
        cut = calibrate(g,pred,y,g,weights)
        self.assertEqual(cut["guard"],0.)
        self.assertEqual(cut["strict"],1.)

    def test_prior_score(self):
        with np.load(RESULTS/"p13_switch_stats.npz",allow_pickle=False) as z:
            gn, y = z["R_pick"][:,0].astype(int), z["R_actual"]
            b, _, value=scores(gn,z["R_bridge"],np.arange(len(gn))//8%4,fit_both(RESULTS))
        selected = np.where(value[:,0]>0,b,gn)
        with (RESULTS/"p13_switch_summary.csv").open(encoding="utf-8") as f:
            row = next(r for r in csv.DictReader(f) if r["panel"] == "R" and r["task"] == "0"
                       and r["policy"] == "positive")
        self.assertEqual(int((selected!=gn).sum()), int(row["switches"]))
        self.assertAlmostEqual((pick(y,selected)-y.min(1)).mean(),float(row["regret"]),places=8)

    @unittest.skipUnless(shutil.which("g++"), "C++ compiler not present")
    def test_native(self):
        from .run import native
        with tempfile.TemporaryDirectory() as folder:
            call = native(Path(folder), self.weights[1], .06)
            got = np.array([call(t,g,b) for t,g,b in zip(self.task,self.gn,self.bill,strict=True)])
            b,gap,score = scores(self.gn,self.bill,self.task,self.weights)
            np.testing.assert_allclose(got[:,1],score[:,1],atol=1e-10,rtol=1e-10)
            np.testing.assert_array_equal(got[:,0],np.where((score[:,1]>.06)&(gap>.05),b,self.gn))
            with self.assertRaises(ValueError):
                call(0,0,np.full(49,np.nan,dtype="f"))


if __name__=="__main__":
    unittest.main()
