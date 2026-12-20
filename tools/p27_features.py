"""History and candidate probes. Angle/torque labels reside in a separate file."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse,ctypes as ct,json,subprocess
import numpy as np
from p26_model import batch,plain_integrate,slice_data
import p26_core as core
from p19_bench import digest,store_json
from p27_generate import SEED
from p21_cache import HERE

SRC=Path(__file__).with_name("p27_probe.cpp")
CODE={p.name:digest(p) for p in [SRC,Path(__file__),HERE/"p11_step.cpp"]}


@lru_cache(None)
def lib(folder):
    so=folder/"probe.so"
    meta=so.with_suffix(".json")
    if not so.is_file():
        subprocess.run(["g++","-O3","-std=c++17","-ffp-contract=off","-fopenmp","-fPIC","-shared",
                        "-I",str(HERE),str(SRC),"-o",str(so)],check=True)
        store_json(meta,CODE)
    assert json.loads(meta.read_text())==CODE
    m=ct.CDLL(str(so.resolve()))
    m.probes27.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*9
    m.probes27.restype=ct.c_int
    return m


def simulate(folder,a,stride):
    assert stride in (1,5)
    rx=a["rx"]
    n=len(rx);k=200//stride
    pars=np.concatenate([a["p"],a["extra"]],axis=1)
    x=[np.ascontiguousarray(v,dtype=np.float64) for v in (rx,pars,a["plan"],a["gain"])]
    assert [v.shape for v in x]==[(n,240,8),(n,8,16),(n,7,200),(n,7)]
    assert np.isin(pars[...,7],[1,2,3,4]).all() and np.all(rx[...,3]>=0)
    assert all(np.isfinite(v).all() for v in x)
    ans=[np.zeros(shape) for shape in ((n,8,24,16),(n,7,k,12),(n,8,7,k,3),(n,8,19),(n,8,4))]
    rc=lib(folder).probes27(n,stride,*(v.ctypes.data for v in x+ans))
    assert rc==0,("reference trajectory mismatch",rc)
    assert all(np.isfinite(v).all() for v in ans)
    return dict(zip(("hist","action","pilot","cut","switch"),[v.astype("f") for v in ans]))


def test(root,folder):
    a=slice_data(batch(root,"train",0),slice(0,32))
    b=simulate(folder,a,1)
    expected=np.concatenate([plain_integrate(root,a,a[k])for k in ("p","extra")],1)
    np.testing.assert_allclose(b["pilot"],expected,atol=2e-7,rtol=2e-6)
    order=[0,2,6,4,3,5,1]
    alt=simulate(folder,dict(a,plan=a["plan"][:,order],gain=a["gain"][:,order]),5)
    np.testing.assert_allclose(alt["action"],b["action"][:,order,::5],atol=1e-7)
    np.testing.assert_array_equal(alt["pilot"],b["pilot"][:,:,order,::5])
    plan=a["plan"].copy()
    plan[:,:,99:]+=.05
    z=simulate(folder,dict(a,plan=plan),1)
    for k in ("hist","cut"):np.testing.assert_array_equal(b[k],z[k])
    np.testing.assert_array_equal(b["action"][:,:,:99],z["action"][:,:,:99])
    np.testing.assert_array_equal(b["pilot"][:,:,:,:99],z["pilot"][:,:,:,:99])
    zero=simulate(folder,dict(a,plan=np.broadcast_to(a["rx"][:,-1,0,None,None],plan.shape),
                              gain=np.zeros_like(a["gain"])),1)
    assert np.abs(zero["action"][...,:6]).max()<1e-6
    assert b["action"][...,:6].max()>0 and b["switch"].max()<=1.
    print("PASS 32 histories x 8 worlds x 7 plans, exact pilot/hold, order and suffix",flush=True)


def location(x,d,split):
    core.ROOTS["fresh"]=SEED
    return (x,"train") if split=="train" else (d/"new"/split,"fresh")


def source(x,d,split,start):
    root,k=location(x,d,split)
    return batch(root,k,start)


def data_tag(x,d,split,start):
    root,k=location(x,d,split)
    return dict(code=CODE,split=split,start=start,
                base=digest(root/k/f"batch_{start:04d}.json"),
                bank=digest(root/"bank"/f"{k}_{start:04d}.json"))


def worker(job):
    x,d,split,start=job
    tag=data_tag(*job)
    path=d/"features"/f"{split}_{start:04d}.npz"
    meta=path.with_suffix(".json")
    if meta.exists():
        assert json.loads(meta.read_text())==dict(tag=tag,sha=digest(path))
        return start
    a=source(*job)
    # Keep pilot outputs at the training interval only. Evaluation always integrates at 1 ms.
    b=simulate(d,a,5)
    np.savez_compressed(path,**{k:v for k,v in b.items() if k!="cut"})
    store_json(meta,dict(tag=tag,sha=digest(path)))
    print("PASS features",split,start,flush=True)
    return start


def retrieve(x,d,split,start):
    path=d/"features"/f"{split}_{start:04d}.npz"
    tag=data_tag(x,d,split,start)
    assert json.loads(path.with_suffix(".json").read_text())==dict(tag=tag,sha=digest(path))
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path)
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    lib(a.d)
    test(a.x,a.d)
    (a.d/"features").mkdir(exist_ok=True)
    jobs=[(a.x,a.d,g,j) for g,n in (("train",1024),("dense",256),("coarse",256)) for j in range(0,n,32)]
    with ProcessPoolExecutor(a.jobs) as pool:
        assert list(pool.map(worker,jobs))==[k[3] for k in jobs]
    print("PASS",len(jobs),"shards")
