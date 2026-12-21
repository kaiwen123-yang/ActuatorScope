"""Offline unit tests. Optional --receipts checks the controlled D-series exports against Git files."""
import sys, unittest
import torch as t
from common import *
import contrast, bypass, decorrelate, peakloss, corrector, simple, pilot

class Revision(unittest.TestCase):
    def test_zero_evidence(self):
        msg=t.zeros(8,11,3)
        t.testing.assert_close(contrast.evidence(msg,"resid"),contrast.evidence(msg,"mean"),rtol=0,atol=0)
        rng=t.Generator().manual_seed(35)
        m=t.randn(7,11,3,generator=rng)
        a=contrast.evidence(m,"resid")
        t.testing.assert_close(a.sum(1),t.ones(7,3))
        self.assertTrue(((a-1/11).abs().sum(1)<1).all())

    def test_silent_moving_current(self):
        x=t.zeros(2,6,12,7)
        x[...,3]=t.arange(12).float()/10
        x[:,:,1:,4]=.1
        s=pilot.odds(x)[0]
        self.assertTrue((s==0).all())
        t.testing.assert_close(bypass.coefficients(x,s,"motion"),t.full_like(s,1/12))
        self.assertTrue((bypass.coefficients(x,s,"dual")!=1/12).any())

    def test_cross_stream(self):
        ids=t.tensor([0]*5+[1]*4)
        x=t.arange(9*12*7).reshape(9,1,12,7)
        u=t.arange(9*4).reshape(9,1,4)
        y=t.arange(18).reshape(9,1,2)
        s=t.zeros(9,1,12)
        for mode,ix in (("rotate",[3,4,0,1,2,7,8,5,6]),("lag",[4,0,1,2,3,8,5,6,7])):
            a,b,c,d=decorrelate.altered((x,u,s,y),ids,mode)
            self.assertTrue(t.equal(x[ix,:,:,3:5],a[:,:,:,3:5]) and t.equal(s,c))
            self.assertTrue(t.equal(u[ix,:,2],b[:,:,2]) and t.equal(y[ix,:,1],d[:,:,1]))
            self.assertTrue(t.equal(u[:,:,[0,1,3]],b[:,:,[0,1,3]]) and t.equal(ids[ix],ids))

    def test_aux(self):
        y=t.zeros(4,4,6,2)
        sy=t.ones(6,2)
        self.assertEqual(float(peakloss.objectives(y,y,sy)),0.)
        z=y.clone();z[:,2,3,1]=1
        z.requires_grad_()
        loss=peakloss.objectives(z,y,sy)
        self.assertGreater(float(loss.detach()),0.)
        self.assertEqual(float(loss.detach()),float(peakloss.objectives(-z.detach(),y,sy)))
        loss.backward()
        self.assertTrue(t.isfinite(z.grad).all() and (z.grad[:,2,3,1]>0).all())

    def test_measurement_update(self):
        rng=np.random.default_rng(13)
        z=rng.normal(size=(16,19));a=z.copy()
        q,i=rng.normal(size=(2,16))
        y=corrector.update(z,q,i,.5,True)
        np.testing.assert_array_equal(a,z)
        np.testing.assert_allclose(y[:,0]-y[:,2],z[:,0]-z[:,2])
        np.testing.assert_allclose(y[:,4],(i+z[:,4])/2)
        np.testing.assert_array_equal(y[:,5:],z[:,5:])
        np.testing.assert_array_equal(y[:,[1,3]],z[:,[1,3]])

    def test_ridge_and_data_boundary(self):
        g=np.random.default_rng(91)
        x=g.normal(size=(32,4));y=g.normal(size=(32,2));mask=np.arange(32)<23
        a=simple.ridge(simple.scale(x,mask),y,mask,.01)
        y[~mask]+=10
        np.testing.assert_allclose(a,simple.ridge(simple.scale(x,mask),y,mask,.01))
        x[~mask]*=100
        np.testing.assert_allclose(a[mask],simple.ridge(simple.scale(x,mask),y,mask,.01)[mask])

    def test_separate_head(self):
        from localpeak import LocalPeak
        g=np.random.default_rng(144)
        x=g.normal(size=(28,6,12,7))
        u=g.normal(size=(28,6))
        y=np.abs(g.normal(size=(28,6)))
        d=g.normal(size=(28,16,6));d[:,0]=u
        z=g.normal(size=(28,6,9))
        v=g.normal(size=(4,16,6));ref=v.copy()
        head=LocalPeak.fit(x[:24],u[:24],y[:24],z[:24],d[:24])
        plain=head.predict(x[24:],u[24:],z[24:],d[24:])
        floor=head.predict(x[24:],u[24:],z[24:],d[24:],v)
        np.testing.assert_array_equal(v,ref)
        np.testing.assert_allclose(floor,np.maximum(plain,abs(v).max(1)))
        with self.assertRaises(ValueError):head.predict(x[24:],u[24:],z[24:])
        first=LocalPeak.fit(x[:24],u[:24],y[:24])
        with self.assertRaises(ValueError):first.predict(x[24:],u[24:],plan=d[24:])
        self.assertTrue(np.isfinite(first.predict(x[24:],u[24:])).all())
        with self.assertRaises(ValueError):head.predict(x[24:],-u[24:],z[24:],d[24:])

    def test_peak_sign_symmetry(self):
        from localpeak import features
        g=np.random.default_rng(116)
        x=g.normal(size=(16,6,12,7));u=g.normal(size=(16,6))
        np.testing.assert_allclose(features(x,u),features(-x,-u))

def receipts():
    verify()
    names=[f"d{i}" for i in range(1,20)]+["d7b","d11axis","d19gpu"]
    for name in names:
        file=OUT/(name+".json")
        obj=json.loads(file.read_text())
        check(obj["design"]=="AS-R36B" and obj["scope"]=="development_only" and
              not obj["hardware"] and not obj["sealed"],"scope")
        check(sha(file)==sha(TOP/"experiments/r36"/file.name),name)
    print("checked",len(names),"controlled summaries")

if __name__=="__main__":
    if "--receipts" in sys.argv:
        receipts()
        sys.argv.remove("--receipts")
    unittest.main(verbosity=2)
