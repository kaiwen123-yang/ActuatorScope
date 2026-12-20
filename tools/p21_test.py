"""Numerical and causal tests of P21 history preprocessing. Uses trained split only."""
import sys
import numpy as np
from pathlib import Path
from p21_cache import native,evidence,observations,predict
from p19_bench import require


def checks(root):
    rng=np.random.default_rng(215101)
    d=rng.normal(size=(4,11,480))
    valid=rng.random((4,240))>.27
    d[0,0]=d[0,1]
    d[1,4]=0
    valid[2]=False
    projected,raw=evidence(d,valid)
    assert projected[0,0].sum()<1e-15 and projected[1,4].sum()==0
    assert not raw[2].any() and not projected[2].any()
    for i in range(len(d)):
        h=d[i]*valid[i].repeat(2)[None]
        for j in range(6):
            other=np.delete(h,j,axis=0).T
            vector=h[j]-other@np.linalg.lstsq(other,h[j],rcond=1e-9)[0]
            np.testing.assert_allclose(projected[i,j],(vector.reshape(24,20)**2).sum(1),atol=1e-9,rtol=0)
    e=native(root)
    with np.load(root/"raw"/"train_0000.npz",allow_pickle=False) as f:
        rx=observations(np.repeat(f["u"][:1],4,0),f["counts"][0],np.repeat(f["fresh"][:1],4,0))
        plan=np.repeat(f["plan"][:1],4,0)
        g=np.repeat(f["gain"][:1],4,0)
    first=predict(e,rx,plan,g)
    dirty=rx.copy()
    dirty[:,:,1:3][dirty[:,:,4]!=0]=.99
    dirty[:,:,5][dirty[:,:,4]!=0]=-2.5
    extra=plan.copy()
    extra[:,:,103:]+=.25
    altered=predict(e,dirty,extra,g)
    reordered=predict(e,rx,plan[:,::-1],g[:,::-1])
    for k in ("info","raw_info","params","weights"):
        np.testing.assert_array_equal(first[k],altered[k])
        np.testing.assert_array_equal(first[k],reordered[k])
    np.testing.assert_array_equal(first["world"][:,:,:,:103],altered["world"][:,:,:,:103])
    require(np.any(first["world"]!=altered["world"]),"future negative control")
    np.testing.assert_array_equal(first["world"],reordered["world"][:,:,::-1])
    with np.load(root/"cache"/"train_0000_0.npz",allow_pickle=False) as stored:
        for k,a in first.items():
            np.testing.assert_array_equal((a[:,:,:,::5] if k=="world" else a).astype("f"),stored[k][:4])
    print("PASS 24 independent least-squares checks, duplicates, missing rows, "
          "command suffix, order, 4-level cache and unchanged history-only posterior")


if __name__=="__main__":
    checks(Path(sys.argv[1]))
