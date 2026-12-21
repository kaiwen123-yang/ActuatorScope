"""Executed P31-blind prefixes, forced seven-way first actions and the frozen feedback continuation."""
import argparse,ctypes as ct,json,subprocess
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p31_cadence import trace
from p31_control import policy,configure,SEEDS
from p31_data import read,inputs,OLD,pc
from p31_clock import CODE as PREV
from p19_bench import digest,store_json
from p26_score import RES
from p32_inputs import ID

HERE=Path(__file__).resolve().parent
CODE={**PREV,"p32_inputs.py":ID,**{k:digest(HERE/k) for k in ("p32_fork.cpp","p32_fork.py")}}
PERIODS=(17,20)


def merged(period):
    assert period in PERIODS
    def readsrc(name):return (HERE/("p31_"+name+".cpp")).read_text()
    # Only change the period constant. Keep the registered 68 ms upper bound.
    core=readsrc("core").replace("constexpr int H=17,",f"constexpr int H={period},")
    assert f"constexpr int H={period}," in core
    control=readsrc("control").replace('#include "p31_core.cpp"',core)
    hold=readsrc("clock").split('extern "C" void hold31')[0].replace('#include "p31_control.cpp"',control)
    return hold+"}\n"+(HERE/"p32_fork.cpp").read_text()


def compile32(v,period,tag,body,code):
    path=v/"cache"/f"{tag}_{period}.so"
    meta=path.with_suffix(".json")
    if not path.exists():
        subprocess.run(["g++","-x","c++","-","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
           "-fopenmp","-I",str(pc.HERE),"-o",str(path)],input=body.encode(),check=True)
        store_json(meta,dict(code=code,period=period,sha=digest(path)))
    assert json.loads(meta.read_text())==dict(code=code,period=period,sha=digest(path))
    return ct.CDLL(str(path.resolve()))


@lru_cache(None)
def lib(v,h):
    fn=compile32(v,h,"fork",merged(h),CODE).forks32
    fn.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*17;fn.restype=None
    return fn


def clocks(b,h):
    seq=trace(b/"ak");out=[]
    for i in range(72):
        ns=seq[i%9][2];k=(i*31)%(len(ns)-20)
        arr=(ns[k:k+16]-ns[k])*1.e-6+(i*7%20+1)
        out.append([max(-1,int(np.floor(arr[arr<=t][-1]-2))) if (arr<=t).any() else -1
                    for t in range(0,200,h)])
    a=np.array(out,dtype=np.int32)
    assert (a<np.arange(a.shape[1])*h).all() and (np.diff(a,axis=1)>=0).all()
    return a


def run(u,v,k,j,raw,sid,h,ix,cl,post):
    inp=[np.ascontiguousarray(q[ix]) for q in inputs(raw,sid)]
    n=len(ix);m=cl.shape[1]
    which=(j*8+ix)%72
    src=cl[which]
    drop=np.zeros((n,m),dtype="u1")
    # Replay measured P31 masks only for part of the 17 ms histories.
    if h==17:drop[:]=post[which]*((ix//2)%2)[:,None]
    cut=np.empty((n,2),np.int32)
    last=(200-3*h)//h
    for i,index in enumerate(ix):
        for t,indices in enumerate((range(0,4),range(4,last+1))):
            options=[z for z in indices if not drop[i,z]]
            if not options:drop[i]=0;options=list(indices)
            cut[i,t]=options[(j+int(index)//2+3*t)%len(options)]
    assert not np.take_along_axis(drop,cut,1).any()
    seed=SEEDS[sid]
    net,threshold=policy(u,seed)["blind"]
    x=np.full((n,2,7,32),np.nan);y=np.full((n,2,7,3),np.nan)
    anchor=np.full((n,2),255,"u1");ids=np.full((n,m),255,"u1");total=np.empty(n)
    lib(v,h)(n,threshold,*(z.ctypes.data for z in [net,*inp,src,drop,cut,x,y,anchor,ids,total]))
    assert np.isfinite(x).all() and np.isfinite(y).all() and y.min()>=0 and anchor.max()<7
    assert np.array_equal(ids==7,drop) and (ids<=7).all()
    np.testing.assert_array_equal(anchor,np.take_along_axis(ids,cut,1))
    np.testing.assert_allclose(np.take_along_axis(y[...,2],anchor[...,None],2)[...,0],
                               np.repeat(total[:,None],2,1),atol=1e-8,rtol=1e-10)
    return dict(x=x.astype("f"),y=y.astype("f"),base=anchor,windows=cut,first=ix,
                source=src,miss=drop,ids=ids,actual=total)


def one(job):
    u,v,k,j,cl,post=job
    sid=(j//32)%3;configure(SEEDS[sid])
    raw=read(u,k,j)
    for h in PERIODS:
        f=v/"cache"/f"reach_{k}_{j:04d}_{h}.npz"
        meta=dict(code=CODE,cohort=k,j=j,period=h,seed=SEEDS[sid],
                  source=digest(u/"cache"/f"{k}_{j:04d}.json"),policy=digest(u/"private/policy.json"))
        if f.with_suffix(".json").exists():
            assert json.loads(f.with_suffix(".json").read_text())==dict(cfg=meta,sha=digest(f))
            continue
        ix=np.flatnonzero((np.arange(256)%2)==(h==20)).astype("i")
        d=run(u,v,k,j,raw,sid,h,ix,cl[h],post)
        np.savez_compressed(f,**d)
        store_json(f.with_suffix(".json"),dict(cfg=meta,sha=digest(f)))
    print("PASS",k,j,flush=True)
    return j


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("b","u","v"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    cl={h:clocks(a.b,h) for h in PERIODS}
    f=RES/"p31_post.npz"
    assert digest(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
    with np.load(f) as z:post=(z["timing"][:,:,2]>17).astype("u1")
    raw=read(a.u,"train1",0);ix=np.arange(4,dtype="i")
    for h in PERIODS:
        v=run(a.u,a.v,"train1",0,raw,0,h,ix,cl[h],post)
        alt=dict(raw,external=raw["external"].copy());alt["external"][:,125:]+=.22
        z=run(a.u,a.v,"train1",0,alt,0,h,ix,cl[h],post)
        np.testing.assert_array_equal(z["x"][:,0],v["x"][:,0])
        np.testing.assert_array_equal(z["ids"][:,:6],v["ids"][:,:6])
        assert np.abs(z["y"]-v["y"]).max()>1e-5
        print("PASS",h,"future external perturbation, executed anchor, nonleaking prefix")
    jobs=[(a.u,a.v,k,j,cl,post) for k in OLD for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as pool:assert list(pool.map(one,jobs))==[j[3] for j in jobs]
    print("PASS 64 reached-state blocks")
