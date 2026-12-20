"""Fresh L2 development root. Split features and labels and retain the full physical hypotheses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import numpy as np
import p22_fresh as f
import p21_cache as pc
from p19_bench import digest, store_json, initial

SEED = 25122001
N = 256
SETUP = dict(seed=SEED,parents=N,view="rotor",history=240,steps=64,code=pc.SIG,
             base=f.r.code(),prepare=digest(Path(__file__)),fresh=digest(Path(f.__file__)))


def integrate(lib,x,p,u,g):
    n,b,t = u.shape
    src = [np.ascontiguousarray(z,dtype=np.float64) for z in (x,p,u,g)]
    assert [a.shape for a in src]==[(n,19),(n,16),(n,b,t),(n,b)]
    assert np.isin(p[:,7],[1.,2.,3.,4.]).all() and np.isfinite(x).all()
    trace = np.empty((n,b,t,9))
    end = np.empty((n,b,19))
    y = np.empty((n,b,t))
    lib.rollout(n,t,b,1,*(z.ctypes.data for z in [*src,trace,end,y]))
    assert np.isfinite(y).all() and np.isfinite(end).all() and np.isfinite(trace).all()
    return trace,end,y


def reconstruct(lib,rx,p):
    u = rx[:,:,0].repeat(4,0)
    trace,end,_ = integrate(lib,initial(u),p.reshape(-1,16),u[:,None],np.zeros((len(u),1)))
    return end[:,0].reshape(-1,4,19),trace[:,0,:,:2].reshape(-1,4,240,2)


def part(args):
    root,start = args
    out = root/f"batch_{start:04d}.npz"
    target = root/f"labels_{start:04d}.npz"
    meta = out.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==dict(cfg=SETUP,sha=digest(out),target=digest(target))
        return start
    with patch.object(f,"SEED",SEED),patch.object(f,"PARENTS",N):
        sensor,y = f.fresh(root,start)
    a = f.visible(sensor,"rotor")
    rx = a["rx"].copy(order="C")
    n = len(rx)
    assert n==256 and (y["key"][:,0]==SEED).all()
    lib = pc.native(root)
    p = np.empty((n,4,16))
    x = np.empty((n,4,19))
    w = np.empty((n,4))
    d = np.empty((n,11,480))
    h = rx.copy()
    missing = rx[:,:,4]!=0
    h[:,:,1:][missing] = 0
    h[:,:,4] = missing
    assert h.dtype==np.float64 and h.flags.c_contiguous
    assert lib.p21_prior(n,*(z.ctypes.data for z in (pc.BANK,h,p,x,w,d)))==0
    rebuilt,_ = reconstruct(lib,rx,p)
    np.testing.assert_array_equal(x,rebuilt)
    info,raw = pc.evidence(d,~missing)
    np.testing.assert_allclose(w.sum(1),1.)
    np.savez_compressed(out,rx=rx,p=p,w=w,info=info,raw_info=raw,plan=a["plan"],gain=a["gain"],ref=a["ref"])
    np.savez_compressed(target,**y)
    store_json(meta,dict(cfg=SETUP,sha=digest(out),target=digest(target)))
    print("PASS",start,flush=True)
    return start


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    f.r.build(a.root,True)
    pc.native(a.root)
    starts=list(range(0,N,32))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        assert list(pool.map(part,[(a.root,j) for j in starts]))==starts
    print("PASS",SEED,N,"recovered all 19 physical and controller states")
