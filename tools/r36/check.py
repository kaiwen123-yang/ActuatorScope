"""Pure offline invariants and signed receipts. No model fitting."""
import unittest,sys
from common import *
from synthetic import check54
from pilot import odds
from roll import advance
import torch

class Contract(unittest.TestCase):
    def test_design(self):
        verify()
        self.assertEqual(CFG["primary"],["T5","T6"])
        self.assertEqual(CFG["H_splits"],["train","validation"])
    def test_analytic(self):
        L,H=check54()
        self.assertEqual((np.argmin(L),np.argmin(H)),(0,2))
    def test_no_future(self):
        t=np.arange(80)*.02
        def pack(y,valid=None):
            if valid is None:valid=np.ones(80,bool)
            return windows(t,y,y,np.zeros_like(y),valid,np.zeros(80),.03,t-.019,.02)
        y=np.arange(80.)[:,None]
        x,u,z,k=pack(y)
        y[18:]+=100
        a,b,c,j=pack(y)
        i=np.flatnonzero(k==18)[0]
        np.testing.assert_array_equal(a[i],x[i]);np.testing.assert_array_equal(u[i],b[i])
        self.assertNotEqual(float(z[i,0,0]),float(c[i,0,0]))
        v=np.ones(80,bool);v[30]=False
        self.assertFalse(any((pack(y,v)[3]>=30)&(pack(y,v)[3]<=42)))
    def test_belief(self):
        x=torch.zeros(10,6,12,7)
        delta,w=odds(x)
        self.assertTrue((delta==0).all())
        self.assertTrue((w==.25).all())
        x=torch.randn_like(x)
        delta,w=odds(x)
        k=torch.tensor([.15,.50,.85,1.05])
        torch.testing.assert_close(delta.sum(-1),((w-.25)*k).sum(-1))
    def test_roll(self):
        rng=np.random.default_rng(679);t=np.arange(50)*.05
        q,i,u=[rng.normal(size=(50,6)) for _ in range(3)]
        a,b,c,_=windows(t,q,i,u,np.ones(50,bool),np.zeros(50),.08,t-.049,.05)
        for k in [0,15,33]:
            est=advance(*[torch.tensor(x[k:k+1]) for x in (a,b,c)])
            torch.testing.assert_close(est,torch.tensor(a[k+1:k+2]),atol=1e-5,rtol=1e-5)
    def test_frozen(self):
        if not (OUT/"pilot.json").exists():self.skipTest("controlled pilot absent")
        for f in ("S","H","K","P","oracle","geo","pilot","physical","factor","arm","guard","challenge","roll"):
            p=OUT/(f+".json");a=json.loads(p.read_text())
            self.assertFalse(a["hardware"] or a["sealed"])
            self.assertEqual(sha(p),sha(TOP/"experiments/r36"/p.name))
        self.assertEqual(json.loads((OUT/"pilot.json").read_text())["models"],240)
if __name__=="__main__":unittest.main(verbosity=2)
