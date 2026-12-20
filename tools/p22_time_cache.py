"""Offline L2 sensitivity to one slot of timing ambiguity. No device access."""
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p22_fresh import fresh,b,tag
from p21_cache import predict,native
from p21_data import FEATURES

EXPECTED="16a132ce91467ae7c85f85f0074b6406a702d52b62ce7d4b28fd5d8b9e6d9c53"
SCENES=("jitter","late","known")
NETS=("full","prior_only","gru")


def shift(rx,delta,known):
    out=rx.copy()
    out[:,:,1:3]=0
    out[:,:,3]=.002
    out[:,:,4]=1
    out[:,:,5]=0
    j=np.arange(4,240,20)[None,:]
    i=np.arange(len(rx))[:,None]
    assert np.all(rx[i,j,4]==0) and np.all((rx[:,:,4]==0).sum(1)==12)
    for col in (1,2,4,5):
        out[i,j+delta,col]=rx[i,j,col]
    if known:
        out[i,j+delta,3]=.002+.001*delta
    assert np.all((out[:,:,4]==0).sum(1)==12)
    return out


def generate(arg):
    root,start=arg
    r=root/"p22"
    path=r/"fresh"/f"batch_{start:04d}.npz"
    assert json.loads(path.with_suffix(".json").read_text())==dict(tag=tag(start),sha=b.digest(path))
    s=r/"hz50"/path.name
    raw=np.fromfile(r/"timing-mask.bin","u1").reshape(256,12)
    delta=raw[start:start+32].repeat(8,axis=0)
    sensor,t=fresh(r,start)
    with np.load(path,allow_pickle=False) as f:
        for k,v in t.items():
            np.testing.assert_array_equal(f[k],v)
    with np.load(s,allow_pickle=False) as f:
        rx=f["rx"].astype(float)
    # Rebuild the input in float64 exactly as in P22 sparse, avoiding
    # discretization from a rounded float32 cache.
    from p19_inputs import visible
    x=visible(sensor,"slow")
    slots=np.arange(240)%20==4
    a=x["rx"][:,slots,1]
    x["rx"][:,slots,2]=1000*np.diff(a,axis=1,prepend=x["rx"][:,:1,0])
    rx64=shift(rx,np.zeros_like(delta),False)
    rx64[:,slots,:]=x["rx"][:,slots,:]
    rx64[:,:,0]=x["rx"][:,:,0]
    rx64[:,:,3]=.002
    rx64[:,:,6]=x["rx"][:,:,6]
    np.testing.assert_array_equal(rx64.astype("f"),rx)
    base=native(r)
    for mode,d in zip(SCENES,(delta,np.ones_like(delta),np.ones_like(delta))):
        observed=shift(rx64,d,mode=="known")
        with np.load(s,allow_pickle=False) as f:
            z={k:f[k].copy() for k in FEATURES}
        ix=np.where(d.any(1))[0]
        for a in range(0,len(ix),64):
            sl=ix[a:a+64]
            p=predict(base,observed[sl],x["plan"][sl],x["gain"][sl])
            for k in FEATURES:
                z[k][sl]=p[k]
        np.testing.assert_array_equal(z["rx"],observed.astype("f"))
        dest=r/"arrival"/f"{mode}_{start:04d}.npz"
        np.savez_compressed(dest,**z)
    print("ready",start,flush=True)
    return start


def build(root):
    r=root/"p22"
    assert b.digest(r/"timing-mask.bin")==EXPECTED
    (r/"arrival").mkdir(exist_ok=True)
    starts=list(range(0,256,32))
    with ProcessPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(generate,[(root,j) for j in starts]))==starts


if __name__=="__main__":
    build(Path(sys.argv[1]))
