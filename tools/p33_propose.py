"""First proposed change on actually executed matched trajectories. Labels stay separate."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import argparse,ctypes as ct,json
import numpy as np
import p32_engine as e
from p31_data import inputs,read,OLD
from p32_tables import sha,RES,SEEDS
from p19_bench import store_json

SRC=Path(__file__).with_suffix(".cpp")
CODE={**e.VERSION,SRC.name:sha(SRC),Path(__file__).name:sha(Path(__file__))}
SOURCE=sha(RES/"p32_fork.json")


@lru_cache(None)
def lib(z):
    m=e.compile32(z,20,"offer",e.merged(20)+e.SRC.read_text()+SRC.read_text(),CODE)
    fn=m.offer33;fn.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ct.c_void_p]*15
    fn.restype=None
    return fn


def pair(z,u,v,sid,obs,src,check=False):
    pol=e.rules(u,v,sid)
    _,th,cut,inc,net=pol["six"]
    n=len(src)
    src=np.ascontiguousarray(src,dtype=np.int32)
    assert src.shape==(n,10) and (src<np.arange(10)*20).all() and src.min()>=-1
    x=np.zeros((n,68));y=np.empty((n,6));a=np.empty((n,10),"u1");b=np.empty_like(a)
    lib(z)(n,th,cut,*(t.ctypes.data for t in [inc,net,*obs,src,x,y,a,b]))
    base,ids,_=e.execute(v,20,obs,pol["inc"],src)
    assert np.isfinite(x).all() and np.isfinite(y).all() and a.max()<7
    change=a!=b
    assert change.sum(1).max()<=1 and not change[:,8:].any()
    first=change.cumsum(1)-change==0
    np.testing.assert_array_equal(b[first],ids[first])
    np.testing.assert_array_equal((a!=ids).any(1),change.any(1))
    np.testing.assert_array_equal(y[~change.any(1)],base[~change.any(1)])
    if check:
        yr,ar,br=e.execute(v,20,obs,pol["six"],src)
        for r,t in ((a,ar),(b,br),(y,yr)):np.testing.assert_array_equal(r,t)
    return dict(x=x.astype("f"),on=change.any(1),tick=np.where(change.any(1),change.argmax(1),-1).astype("i1"),
                metrics=np.stack([base,y]).astype("f"),actions=np.stack([ids,a]))


def meta(u,key,j):
    return dict(code=CODE,source=SOURCE,cohort=key,start=j,old=sha(u/"cache"/f"{key}_{j:04d}.json"))


def build(job):
    z,u,v,key,j,clock=job
    e.configure(5101)
    f=z/"cache"/f"offer_{key}_{j:04d}.npz"
    cfg=meta(u,key,j)
    if f.with_suffix(".json").exists():
        assert json.loads(f.with_suffix(".json").read_text())==dict(cfg=cfg,sha=sha(f))
        return j
    raw=read(u,key,j)
    src=clock[(8*j+np.arange(256))%72]
    rows=[pair(z,u,v,sid,inputs(raw,sid),src,j==0) for sid in range(3)]
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    store_json(f.with_suffix(".json"),dict(cfg=cfg,sha=sha(f)))
    print("PASS",key,j,sum(r["on"].sum() for r in rows),flush=True)
    return j


def data(z,u,key):
    pieces=[];sign=[]
    for j in range(0,256,32):
        f=z/"cache"/f"offer_{key}_{j:04d}.npz";m=f.with_suffix(".json")
        assert json.loads(m.read_text())==dict(cfg=meta(u,key,j),sha=sha(f))
        sign.append(sha(m))
        with np.load(f,allow_pickle=False) as r:pieces.append({k:r[k] for k in r.files})
    return {k:np.concatenate([r[k] for r in pieces],axis=2 if k in ("metrics","actions") else 1)
            for k in pieces[0]},sign


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("b","u","v","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=6);a=p.parse_args()
    clock=e.clocks(a.b,20);lib(a.z)
    tasks=[(a.z,a.u,a.v,k,j,clock) for k in OLD for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as ex:assert list(ex.map(build,tasks))==[t[-2] for t in tasks]
    print("PASS 32 proposal blocks")
