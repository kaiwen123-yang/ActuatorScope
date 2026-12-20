"""Synthetic checks of transfer and held-tail interfaces, no device or evaluation data."""
import unittest
import numpy as np

from p24_calibrate import fit,apply,moments,predictors,forecasts,calibrate,make_decisions,SEEDS,KINDS
from p24_generate import innovations


class Forecasts(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(10)
        d = rng.normal(size=(32,1,6,200))
        g,r = moments(d,-d[:,0]*.32)
        x = np.empty((32,0))
        np.testing.assert_allclose(apply(fit(x,g,r),x),.32)
        z = np.zeros_like(g)
        np.testing.assert_array_equal(apply(fit(x,z,np.zeros_like(r)),x),np.zeros_like(r))

    def test_whitened_observation(self):
        x = np.zeros((2,240,8))
        x[:,:,3] = .002
        x[:,:,1] = np.maximum(np.arange(240)-2,0)
        z = np.zeros((2,4,240,2))
        z[...,0] = np.arange(240)
        x[:,200:,5] = .16
        err = innovations(x,z)
        np.testing.assert_allclose(err[:,0],0.)
        np.testing.assert_allclose(err[:,1,:,0],0.)
        np.testing.assert_allclose(err[:,1,:,1],2.)
        x[:,204,4] = 1
        x[:,204,5] = 1000
        np.testing.assert_allclose(innovations(x,z),err)

    def test_permutation(self):
        rng = np.random.default_rng(12)
        n = 40
        a = dict(info=rng.uniform(size=(n,6,24)),grid=rng.normal(size=(n,7,200)),
                 weights=rng.dirichlet(np.ones(4),n),world=rng.normal(size=(n,4,7,200)),
                 errors=rng.uniform(size=(n,2,4,2)))
        for k in KINDS:
            for s in SEEDS:
                a[f"{k}_{s}"] = rng.normal(size=(n,7,200))
        fits = calibrate(a,rng.normal(size=(n,7,200)))
        ref = np.zeros((n,200))
        out = make_decisions(a,fits,ref)
        ids = [0,4,3,2,1,6,5]
        perm = {k:val[:,ids] if val.shape==(n,7,200) else val for k,val in a.items()}
        perm["world"] = a["world"][:,::-1][:,:,ids]
        perm["weights"] = a["weights"][:,::-1]
        perm["errors"] = a["errors"][:,:,::-1]
        alt = make_decisions(perm,fits,ref)
        for name in out:
            for (y,m,_),(z,j,_) in zip(out[name],alt[name]):
                np.testing.assert_allclose(y[:,ids],z,atol=1e-9)
                np.testing.assert_array_equal(m,np.array(ids)[j])
        # Tail diagnostics alone cannot change no-tail interventions.
        changed = {**a,"errors":a["errors"]*40}
        other = make_decisions(changed,fits,ref)
        for k in ("context","constant","fir_global","fir_context"):
            for y,z in zip(out[k],other[k]):
                np.testing.assert_array_equal(y[0],z[0])


if __name__=="__main__":
    unittest.main()
