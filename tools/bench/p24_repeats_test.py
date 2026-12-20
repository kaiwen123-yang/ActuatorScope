"""Synthetic regression checks, no device or recorded signals."""
import unittest

import numpy as np
from tools.bench.p24_repeats import predict, interpolation


class Repeats(unittest.TestCase):
    def test_template(self):
        keys = [(40,), (70,)] * 2
        h = np.zeros((4,10,5))
        y = np.array([np.full((10,3),i) for i in (2.,3.)])
        tr = np.array([1,1,0,0],bool)
        for f in ((),(0,),(0,1,2),(0,1,2,3,4)):
            np.testing.assert_allclose(predict(keys,h,y,tr,~tr,f),y)
        # No test information in fit or centering, including within the same test fold.
        h[3] = 1e3
        np.testing.assert_allclose(predict(keys,h,y,tr,~tr,(0,1))[0],y[0])
        with self.assertRaises(AssertionError):
            predict(keys,h,y,tr,tr,())

    def test_optional_channel(self):
        h = np.zeros((6,10,5))
        h[:, :, 1] = np.array([10,-10]*3)[:,None]
        y = h[:,:,:3] / 10
        tr = np.arange(6)<4
        a = predict([1]*6,h,y[tr],tr,~tr,(0,))
        b = predict([1]*6,h,y[tr],tr,~tr,(0,1))
        self.assertLess(np.linalg.norm(b-y[~tr]), np.linalg.norm(a-y[~tr]))

    def test_middle(self):
        data = [dict(name=group,run=r,key=(s,6,d),history=np.full((10,5),s),future=np.full((10,3),s))
                for group in ("short","paired") for r in (1,2,3)
                for s in (40,50,70) for d in ("negative","positive")]
        for row in interpolation(data):
            self.assertEqual(row["q_deg"],10. if row["method"]=="nearest40" else 0.)


if __name__=="__main__":
    unittest.main()
