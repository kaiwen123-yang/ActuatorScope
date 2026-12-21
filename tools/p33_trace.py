"""P32 independent shift, now seen. Cross initialization, propagation and posterior factors."""
import argparse,ctypes as ct
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import p32_engine as e
from p32_belief import get,scenario
from p32_tables import receipt,RES,sha
from p19_bench import store_json

SRC=Path(__file__).with_suffix(".cpp")
CODE={**e.VERSION,SRC.name:sha(SRC),Path(__file__).name:sha(Path(__file__))}
# Bits 0, 1, 2 switch historical state, propagation coefficients, initial posterior.
NAMES=[f"mix{i}" for i in range(8)]+["freeze0","freeze7","correct0","correct7","shared7"]
KEY="r_shift"


@lru_cache(None)
def native(z):
    lib=e.compile32(z,20,"trace",e.merged(20)+e.SRC.read_text()+SRC.read_text(),CODE)
    fn=lib.trace33;fn.argtypes=[ct.c_int]*2+[ct.c_double]*2+[ct.c_void_p]*16
    fn.restype=ct.c_int
    return fn


def run(z,pol,inp,src,mode,fixed=None):
    _,th,cut,inc,net=pol
    n=len(src)
    assert src.shape==(n,10) and src.min()>=-1 and (src<np.arange(10)*20).all()
    src=np.ascontiguousarray(src,dtype=np.int32)
    given=np.full((n,10),-1,"i") if fixed is None else np.ascontiguousarray(fixed,dtype="i")
    assert given.shape==(n,10) and given.max()<7 and given.min()>=-1
    r=np.empty((n,6));a=np.empty((n,10),"u1");d=np.empty((n,10,5));w=np.empty((n,10,8))
    code=native(z)(n,mode,th,cut,*(x.ctypes.data for x in [inc,net,*inp,src,given,r,a,d,w]))
    assert code==0 and np.isfinite(r).all() and a.max()<7 and np.isfinite(d).all() and w.min()>=0
    np.testing.assert_allclose(w.sum(-1),1.)
    return r,a,d,w


def views(v,j,sid):
    raw=e.read(v,KEY,j);belief=get(v,KEY,j)
    return [e.inputs(scenario(raw,belief,k,sid),sid) for k in (1,2)]


def one(job):
    z,u,v,j,sid,src,base_y,base_ids=job
    e.configure(e.SEEDS[sid])
    old,new=views(v,j,sid);pol=e.rules(u,v,sid)["six"]
    rows=[]
    for idx,flags in enumerate([*range(8),0,7,0,7,7]):
        values=[new[k] if flags&(1<<k) else old[k] for k in range(3)]+old[3:]
        mode=1 if idx in (8,9) else 2 if idx in (10,11) else 0
        forced=base_ids[0] if idx==12 else None
        y,a,d,w=run(z,pol,values,src,mode,forced)
        if idx in (0,7):
            which=int(idx==7)
            np.testing.assert_array_equal(a,base_ids[which])
            np.testing.assert_array_equal(y.astype("f"),base_y[which])
        if forced is not None:np.testing.assert_array_equal(y.astype("f"),base_y[0])
        if j==sid==0:
            e.recheck(v/"roots"/KEY/"dense",values,20,a if forced is None else forced,y)
            if mode==2:
                alt=[x[:8].copy() for x in values];alt[-1][:,83:]+=.27
                test=run(z,pol,alt,src[:8],mode)
                np.testing.assert_array_equal(test[1][:,:5],a[:8,:5])
                np.testing.assert_array_equal(test[3][:,:5],w[:8,:5])
        rows.append((y,a,d,w))
    # Swapping the initial state cannot change an observer's prior before a measurement.
    np.testing.assert_array_equal(rows[0][3][:,0],rows[1][3][:,0])
    for k in (8,9):assert not rows[k][2][...,3].any()
    tv=np.stack([.5*np.abs(rows[0][3]-rows[k][3]).sum(-1) for k in (7,12)])
    print("PASS",j,sid,flush=True)
    return (np.stack([r[0] for r in rows]),np.stack([r[1] for r in rows]),
            np.stack([r[2].reshape(32,8,10,5).mean(1) for r in rows]),tv.reshape(2,32,8,10).mean(2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("u","v","z"):cli.add_argument(k,type=Path)
    cli.add_argument("--jobs",type=int,default=6);a=cli.parse_args()
    native(a.z)
    m,r=receipt("replica")
    assert m["names"][3:6:2]==["weight_six","joint_six"]
    assert m["inputs"][16:]==[sha(a.v/"cache"/f"belief_{KEY}_{j:04d}.json") for j in range(0,256,32)]
    tasks=[]
    for s in range(3):
        for j in range(0,256,32):
            sl=slice(8*j,8*j+256)
            tasks.append((a.z,a.u,a.v,j,s,r["source"][np.arange(2048)[sl]%72],
                       r["metrics"][2,s,3:6:2,sl],r["choices"][2,s,3:6:2,sl]))
    with ProcessPoolExecutor(a.jobs) as pool:out=list(pool.map(one,tasks))
    data={}
    for j,name in enumerate(("metrics","choices","trace","tv")):
        row=np.stack([np.concatenate([item[j] for item in out[i:i+8]],1) for i in (0,8,16)])
        data[name]=row if j==1 else row.astype("f")
    f=a.z/"export/p33_trace.npz";assert not f.exists()
    np.savez_compressed(f,**data)
    store_json(f.with_suffix(".json"),dict(sha=sha(f),code=CODE,hardware=False,names=NAMES,seed=32122104,
                fields=["load_angle_mrad","motor_angle_mrad","iq_A","posterior_tv","margin"],source=sha(RES/"p32_replica.json")))
    print("PASS 13 traces, including a common command prefix")
