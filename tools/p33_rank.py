"""Per-tick comparison of three observers under commands actually selected by weight_six."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import argparse,ctypes as ct
import numpy as np
from p33_trace import views,KEY,e,SRC as TRACE,receipt,sha,RES,store_json,CODE as BASE

SRC=Path(__file__).with_suffix(".cpp")
CODE={**BASE,SRC.name:sha(SRC),Path(__file__).name:sha(Path(__file__))}
FIELDS=["action","angle","pair","regret_base","regret_inc","regret_rule","base","inc","rule","best","margin","estimated_gap","cost_bias"]


@lru_cache(None)
def lib(z):
    body=e.merged(20)+e.SRC.read_text()+TRACE.read_text()+SRC.read_text()
    m=e.compile32(z,20,"rank",body,CODE);fn=m.common33
    fn.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ct.c_void_p]*17;fn.restype=ct.c_int
    return fn


def one(job):
    u,v,z,j,sid,src,ids,expected=job
    e.configure(e.SEEDS[sid])
    old,new=views(v,j,sid)
    _,th,cut,inc,net=e.rules(u,v,sid)["six"]
    x=np.empty((256,10,3,len(FIELDS)));y=np.empty((256,6))
    src=np.ascontiguousarray(src,dtype=np.int32);ids=np.ascontiguousarray(ids,dtype="u1")
    assert ids.shape==src.shape==(256,10) and ids.max()<7
    assert (src<np.arange(10)*20).all() and src.min()>=-1
    rc=lib(z)(256,th,cut,*(a.ctypes.data for a in [inc,net,*old,*new[:3],src,ids,x,y]))
    assert rc==0 and np.isfinite(x).all()
    np.testing.assert_array_equal(y.astype("f"),expected)
    np.testing.assert_array_equal(x[:,:,0,8],ids)
    np.testing.assert_array_equal(x[:,:,:,9],np.repeat(x[:,:,:1,9],3,axis=2))
    print("PASS",sid,j,flush=True)
    return x.astype("f")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("u","v","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args();lib(a.z)
    m,r=receipt("replica")
    assert m["inputs"][16:]==[sha(a.v/"cache"/f"belief_{KEY}_{j:04d}.json") for j in range(0,256,32)]
    jobs=[]
    for s in range(3):
        for j in range(0,256,32):
            sl=slice(8*j,8*j+256)
            jobs.append((a.u,a.v,a.z,j,s,r["source"][np.arange(2048)[sl]%72],
                         r["choices"][2,s,3,sl],r["metrics"][2,s,3,sl]))
    with ProcessPoolExecutor(a.jobs) as ex:rows=list(ex.map(one,jobs))
    metrics=np.concatenate(rows,0).reshape(3,2048,10,3,len(FIELDS))
    f=a.z/"export/p33_rank.npz";assert not f.exists()
    np.savez_compressed(f,metrics=metrics)
    store_json(f.with_suffix(".json"),dict(code=CODE,hardware=False,sha=sha(f),source=sha(RES/"p32_replica.json"),
          plan=sha(RES.parent/"experiments/phase1/p33_budget_plan.md"),fields=FIELDS,seed=32122104))
    print("PASS all executed prefixes",metrics.shape)
