"""Prepare a history-compatible bank. Operators only receive arrived telemetry and old hypotheses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,ctypes as ct,subprocess
from functools import lru_cache
import numpy as np
import p21_cache as pc
from p19_bench import digest,store_json
from p26_model import batch
import p26_core as core
import p27_features as features
from p28_generate import SEEDS

HERE=Path(__file__).resolve().parent
TAG={**core.CODE,**features.CODE,**{k:digest(HERE/k) for k in ("p28_bank.py","p28_bank.cpp","p28_generate.py")}}
ROOTS={"dev":27122101,"cal":27122103,**SEEDS}
VIEWS=("dense","coarse")


@lru_cache(None)
def lib(b):
    f=b/"cache/test28.so"
    if not f.exists():
        subprocess.run(["g++","-std=c++17","-O3","-fPIC","-fopenmp","-ffp-contract=off",
                        "-shared","-I",str(pc.HERE),str(HERE/"p28_bank.cpp"),"-o",str(f)],check=True)
        store_json(f.with_suffix(".json"),TAG)
    assert json.loads(f.with_suffix(".json").read_text())==TAG
    c=ct.CDLL(str(f.resolve())).test28
    c.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4;c.restype=None
    return c


def location(x,d,b,panel):
    if panel=="train":return x,"train"
    k,v=panel.split("_")
    core.ROOTS["fresh"]=ROOTS[k]
    return ((d/{"dev":"new","cal":"follow"}[k] if k in ("dev","cal") else b/"new"/k)/v,"fresh")


def pool(extra):
    # Each delay sends one original profile and four physically coupled neighbors.
    items=[extra]
    for shift in (-1,1):
        p=extra.copy()
        den=1./p[...,10]-shift
        ok=(p[...,7]+shift>=1)&(p[...,7]+shift<=4)&(den>=1)&(den<=6.25)
        p[...,7]+=shift*ok
        p[...,10]=np.where(ok,1./np.maximum(1.,den),p[...,10])
        items.append(p)
    for val in (.62,1./.62):
        p=extra.copy()
        scale=np.clip(val,np.maximum(2.5/p[...,11],500./p[...,12]),
                           np.minimum(1.e4/p[...,11],1.e8/p[...,12]))
        p[...,11:13]*=scale[...,None]
        items.append(p)
    return np.concatenate(items,axis=1)


def propose(b,rx,p,extra):
    n=len(rx)
    u=np.ascontiguousarray(rx,dtype=np.float64)
    cand=np.ascontiguousarray(np.concatenate([p,pool(extra)],1),dtype=np.float64)
    assert cand.shape==(n,24,16)
    e=np.empty((n,24,5));z=np.empty((n,24,25))
    lib(b)(n,24,*(t.ctypes.data for t in (u,cand,e,z)))
    assert np.isfinite(e).all() and np.isfinite(z).all()
    # d and filter partners preserve the low-frequency first moment, including no-op endpoints.
    tau=cand[...,7]+1./cand[...,10]-1.
    ramp=cand[...,11]/cand[...,12]
    for j in (8,12):np.testing.assert_allclose(tau[:,4:8],tau[:,j:j+4],atol=1.e-10)
    for j in (16,20):np.testing.assert_allclose(ramp[:,4:8],ramp[:,j:j+4],atol=1.e-10)
    same=np.all(cand[:,:,None]==cand[:,None,:],axis=-1)
    raw=np.log1p(e[...,0])
    dist=np.sqrt(np.mean((z[:,:,None]-z[:,None,:])**2,-1))
    rows=np.arange(n)
    def select(novel):
        sel=np.tile(np.arange(4),(n,1))
        cost=raw.copy()
        cost[:,:4]=np.inf
        for j in range(4):
            unique=~np.any(same[rows[:,None],sel],1)
            delta=dist[rows[:,None],sel].min(1)
            best=cost.min(1)
            valid=unique & (cost<=best[:,None]+.22)
            # Never discard an original-only feasible solution because of a duplicate.
            valid=np.where(valid.any(1,keepdims=True),valid,cost==best[:,None])
            pref=cost-(.12 if novel and j else 0.)*np.log1p(delta/2.)
            k=np.where(valid,pref,np.inf).argmin(1)
            assert (k>=4).all()
            cost[rows,k]=np.inf
            sel=np.column_stack([sel,k])
        return sel
    data={}
    for name,sel in (("old",np.tile(np.arange(8),(n,1))),("fit",select(False)),("pair",select(True))):
        ix=rows[:,None]
        data[name]=(cand[ix,sel[:,4:]],e[ix,sel],sel[:,4:],np.stack([
            raw[ix,sel[:,4:]].mean(1),np.std(z[ix,sel],1).mean(-1),
            (sel[:,4:]>=8).mean(1)],1))
    return data


def replace(a,rec):
    return dict(a,extra=rec[0],errors=rec[1])


def task(args):
    x,d,b,panel,start=args
    root,k=location(x,d,b,panel)
    a=batch(root,k,start)
    out=b/"cache"/f"{panel}_{start:04d}.npz"
    meta=out.with_suffix(".json")
    tag=dict(code=TAG,panel=panel,start=start,source=digest(root/k/f"batch_{start:04d}.json"),
              bank=digest(root/"bank"/f"{k}_{start:04d}.json"))
    if meta.exists():
        assert json.loads(meta.read_text())==dict(tag=tag,sha=digest(out))
        return start
    banks=propose(b,a["rx"],a["p"],a["extra"])
    np.testing.assert_allclose(banks["old"][1],a["errors"],rtol=1.e-9,atol=1.e-9)
    data={name+"_"+key:item for name,v in banks.items() for key,item in zip(("extra","errors","indices","diag"),v)}
    if panel=="train":
        for name in ("fit","pair"):
            z=features.simulate(d,replace(a,banks[name]),5)
            for key in ("hist","action","pilot"):data[name+"_"+key]=z[key]
    np.savez_compressed(out,**data)
    store_json(meta,dict(tag=tag,sha=digest(out)))
    print(panel,start,np.round(banks["pair"][3].mean(0),4),flush=True)
    return start


def get(x,d,b,panel,start):
    root,k=location(x,d,b,panel)
    a=batch(root,k,start)
    out=b/"cache"/f"{panel}_{start:04d}.npz"
    tag=dict(code=TAG,panel=panel,start=start,source=digest(root/k/f"batch_{start:04d}.json"),
             bank=digest(root/"bank"/f"{k}_{start:04d}.json"))
    assert json.loads(out.with_suffix(".json").read_text())==dict(tag=tag,sha=digest(out))
    with np.load(out,allow_pickle=False) as f:
        return root,k,a,{key:f[key] for key in f.files}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("x","d","b"):p.add_argument(arg,type=Path)
    p.add_argument("--jobs",type=int,default=7);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    lib(a.b)
    jobs=[(a.x,a.d,a.b,"train",i) for i in range(0,1024,32)]
    jobs.extend((a.x,a.d,a.b,k+"_"+v,i) for k in ROOTS for v in VIEWS for i in range(0,256,32))
    if a.check:
        task(jobs[0]);raise SystemExit(0)
    with ProcessPoolExecutor(a.jobs) as p:
        assert list(p.map(task,jobs))==[j[4] for j in jobs]
    print("PASS all 96 matched banks")
