"""Check one-step chronology and the ability to change a predicted action contrast."""
import unittest
import numpy as np
from tools.bench.p24_wave import H,L,estimate,MODELS,observed,design


class WaveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.train = dict(u=rng.normal(size=(50,L+H)),hist=rng.normal(size=(50,3,L)),
                          y=rng.normal(size=(50,H,3)))
        self.q = {k:v[:2].copy() for k,v in observed(self.train).items()}

    def test_no_future(self):
        q = {k:v.copy() for k,v in self.q.items()}
        q["u"][:,L+5:] += 7.
        for mode in MODELS:
            a = estimate(self.train,self.q,mode)[0]
            b = estimate(self.train,q,mode)[0]
            np.testing.assert_allclose(a[:,:5],b[:,:5],atol=1e-12)
            if mode.endswith("hold"):
                np.testing.assert_allclose(a,b,atol=1e-12)
            with self.assertRaises(AssertionError):
                estimate(self.train,dict(self.q,y=np.zeros((2,H,3))),mode)

    def test_action_state(self):
        # Swap the history while holding the planned change and previous commands fixed.
        self.q["u"][1] = self.q["u"][0]
        b = {k:v.copy() for k,v in self.q.items()}
        b["u"][:,L:] += .4
        for name in ("state_add","qvi","state_interaction"):
            d = design(b,name)[0]-design(self.q,name)[0]
            if name=="state_interaction":
                self.assertGreater(np.linalg.norm(d[1]-d[0]),.01)
            else:
                np.testing.assert_allclose(d[1],d[0],atol=1e-12)


if __name__=="__main__":
    unittest.main()
