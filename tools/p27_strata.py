"""Scoring labels only. Re-run independent P19 simulation to audit actual joint activation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import numpy as np
import p19_reference as r
import p19_bench as b
import p26_core as core
from p27_generate import SEED


def one(args):
    d,j=args
    root=d/"new/dense"
    core.ROOTS["fresh"]=SEED
    y=core.labels(root,"fresh",j)
    with patch.dict(b.SEEDS,dev=(SEED,256)):
        src=b.batch("dev",j)
    out=b.simulate(r.build(root/"fresh",True),src,64)
    np.testing.assert_array_equal(y["y"],out["y"][...,[4,2,3]].astype("f"))
    with np.load(root/"fresh"/f"labels_{j:04d}.npz",allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["key"],src["key"])
    h=out["history_flags"][:,:,1:].astype(int)
    f=out["flags"][:,:,:,1:].astype(int)
    assert h.shape==(256,240,2) and f.shape==(256,7,200,2)
    # 0 free; 1 speed only; 2 acceleration only; 3 both at least once.
    # Also record fraction of ticks for which V and A bind simultaneously.
    before=h.any(1).astype(int)
    after=f.any((1,2)).astype(int)
    code=before[:,0]+2*before[:,1]
    future=after[:,0]+2*after[:,1]
    # Two-bit activation pattern per tick and action-specific switching.
    changed=np.any(f[:,1:]!=f[:,:1],axis=-1)
    diff=changed.mean((1,2))
    labels=np.column_stack([code,future,h.mean(1),f.mean((1,2)),(h.sum(2)==2).mean(1),
                        (f.sum(3)==2).mean((1,2)),diff,(np.diff(h,axis=1)<0).sum((1,2))])
    print("label check",j,flush=True)
    return labels


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    r.build(a.work/"new/dense/fresh",True)
    with ProcessPoolExecutor(a.jobs) as pool:
        flags=np.concatenate(list(pool.map(one,[(a.work,j) for j in range(0,256,32)])))
    assert flags.shape==(2048,10)
    np.save(a.work/"diagnostic"/"true_flags.npy",flags)
    print("PASS scoring flags for 2048 histories")
