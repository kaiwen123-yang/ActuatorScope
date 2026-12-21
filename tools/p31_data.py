"""Labels for executed three-step action differentials, old roots only."""
from pathlib import Path
import argparse,json,time,subprocess,ctypes as ct
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p31_prepare import read,CODE as BASE
import p21_cache as pc
from p19_bench import digest,store_json

HERE=Path(__file__).resolve().parent
CORE=HERE/"p31_core.cpp"
CODE={**BASE,CORE.name:digest(CORE),Path(__file__).name:digest(Path(__file__)), "p11_step.cpp":digest(pc.HERE/"p11_step.cpp")}
OLD=("train1","train2","cal","diagnosis")
FIELDS=["first","first_rms","three","rms","peak_Iq","peak_shaft","sat","max_error"]


def compile_lib(u,src,versions):
    path=u/"cache"/(src.stem+".so")
    if not path.exists():
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-fopenmp","-fPIC","-shared",
                       "-I",str(pc.HERE),str(src),"-o",str(path)],check=True)
        store_json(path.with_suffix(".json"),versions)
    assert json.loads(path.with_suffix(".json").read_text())==versions
    return ct.CDLL(str(path.resolve()))


@lru_cache(None)
def library(u):
    f=compile_lib(u,CORE,CODE).labels31
    f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*11;f.restype=None
    return f


def inputs(raw,sid=None,sl=slice(None)):
    w=raw["weights"]
    if sid is not None:w=w[sid]
    else:w=w[(np.arange(w.shape[1])//8//4)%3,np.arange(w.shape[1])]
    arr=[raw[k] for k in ("state","par")]+[w]+[raw[k] for k in ("reference","cut","truep","mech","external")]
    v=[np.ascontiguousarray(z[sl],dtype=np.float64) for z in arr]
    n=len(v[0])
    assert [z.shape for z in v]==[(n,8,19),(n,8,16),(n,8),(n,200),(n,19),(n,16),(n,4),(n,200)]
    assert np.allclose(v[2].sum(1),1.) and all(np.isfinite(z).all() for z in v)
    return v


def label(u,v,age=2):
    n=len(v[0])
    features=np.empty((n,3,7,24))
    scores=np.empty((n,3,7,8))
    ids=np.empty((n,3),np.int32)
    library(u)(n,age,*(a.ctypes.data for a in v+[features,scores,ids]))
    assert np.isfinite(features).all() and np.isfinite(scores).all() and scores.min()>=0
    assert (ids>=0).all() and (ids<7).all()
    selected=np.take_along_axis(features[...,0],ids[:,:,None],axis=2)[...,0]
    assert (selected-features[...,0].min(2)).max()<=1.001e-6
    np.testing.assert_allclose(scores[...,2],scores[...,3]+2*scores[...,4]+2*scores[...,5]+10*scores[...,6])
    return features,scores,ids


def one(job):
    u,k,j=job
    path=u/"cache"/f"labels_{k}_{j:04d}.npz"
    cfg=dict(code=CODE,group=k,first=j,age=2,source=digest(u/"cache"/f"{k}_{j:04d}.json"))
    if path.with_suffix(".json").exists():
        assert json.loads(path.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(path))
        return j
    raw=read(u,k,j)
    start=time.monotonic()
    f,s,p=label(u,inputs(raw))
    np.savez_compressed(path,x=f.astype("f"),target=s.astype("f"),base=p.astype("u1"))
    store_json(path.with_suffix(".json"),dict(cfg=cfg,sha=digest(path)))
    print(k,j,round(time.monotonic()-start,2),flush=True)
    return j


def data(u,key):
    rows=[]
    for j in range(0,256,32):
        path=u/"cache"/f"labels_{key}_{j:04d}.npz"
        cfg=dict(code=CODE,group=key,first=j,age=2,source=digest(u/"cache"/f"{key}_{j:04d}.json"))
        assert json.loads(path.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(path))
        with np.load(path,allow_pickle=False) as a:rows.append({k:a[k] for k in a.files})
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def check(u):
    raw=read(u,"train1",0)
    v=inputs(raw,sl=slice(0,8))
    t=time.monotonic();x,y,ids=label(u,v)
    print("pilot seconds",time.monotonic()-t,flush=True)
    altered=[z.copy() for z in v]
    altered[-1][:,90:]+=.17
    a,b,q=label(u,altered)
    np.testing.assert_array_equal(a[:,:2],x[:,:2])
    np.testing.assert_array_equal(q[:,:2],ids[:,:2])
    np.testing.assert_array_equal(b[:,0],y[:,0])
    assert np.max(abs(b[:,1:]-y[:,1:]))>1.e-6
    weightchange=[z.copy() for z in v];weightchange[5][:,4]*=1.1
    other,_,p=label(u,weightchange)
    np.testing.assert_array_equal(other[:,0],x[:,0])
    np.testing.assert_array_equal(p[:,0],ids[:,0])
    print("PASS prefix isolation including hidden inertia and future loads")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("u",type=Path);p.add_argument("--jobs",type=int,default=9)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    library(a.u)
    if a.check:check(a.u);raise SystemExit
    tasks=[(a.u,k,j) for k in OLD for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(one,tasks))==[j for _,_,j in tasks]
    print("PASS",len(tasks),"fork blocks")
