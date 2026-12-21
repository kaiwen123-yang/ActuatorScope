"""Additional matched-horizon physics control and held-fork diagnostics."""
import argparse,ctypes as ct
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from p31_data import inputs,data,compile_lib
from p31_control import configure,SEEDS,SPECS,where,read,replay,VERSION,digest,store_json

SRC=Path(__file__).with_suffix(".cpp")
CODE={**VERSION,Path(__file__).name:digest(Path(__file__)),SRC.name:digest(SRC)}

@lru_cache(None)
def func(u):
    f=compile_lib(u,SRC,CODE).short31
    f.argtypes=[ct.c_int]+[ct.c_void_p]*10;f.restype=None
    return f


def one(job):
    u,t,k,sid,j=job
    configure(5101)
    root=where(t,u,k)
    v=inputs(read(u,k,j),sid)
    picks=np.zeros((256,12),dtype="u1");scores=np.zeros((256,6))
    func(u)(256,*(z.ctypes.data for z in v+[scores,picks]))
    assert np.isfinite(scores).all() and picks.max()<7
    if sid==0 and j==0:replay(root,v,scores,picks)
    return scores,picks


def assemble(pkg,idx):
    z=np.stack([np.concatenate([v[idx] for v in pkg[i:i+8]]) for i in range(0,len(pkg),8)])
    return z.reshape(4,3,*z.shape[1:])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("t",type=Path);p.add_argument("u",type=Path);p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    func(a.u)
    h=data(a.u,"diagnosis")["x"].reshape(6144,7,24)
    # Retain the first index unless an alternative beats it by more than 1e-6 mrad.
    ids=np.zeros((2,len(h)),dtype="u1")
    for i,c in enumerate((1,2)):
        for j in range(1,7):
            improve=h[:,j,c]<h[np.arange(len(h)),ids[i],c]-1.e-6
            ids[i,improve]=j
    jobs=[(a.u,a.t,k,sid,j) for k in SPECS for sid in range(3) for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows=[]
        for i,z in enumerate(pool.map(one,jobs)):
            rows.append(z)
            if i%8==7:print("PASS horizon shards",i+1,flush=True)
    path=a.u/"export/p31_horizon.npz"
    assert not path.exists()
    np.savez_compressed(path,metrics=assemble(rows,0).astype("f"),picks=assemble(rows,1),forks=ids)
    store_json(path.with_suffix(".json"),dict(code=CODE,sha=digest(path),loads=list(SPECS),hardware=False,
        plan=digest(SRC.parents[1]/"experiments/phase1/p31_horizon_plan.md"),seeds=list(SEEDS)))
    print("PASS matched 51 ms horizon")
