"""Profile the coupled drive, and provide the physical path with its three forward derivatives."""
import argparse,ctypes as ct,json,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import p21_cache as pc
from p19_bench import digest,store_json
from p25_prepare import reconstruct,integrate
from p26_data import ROOTS
SOURCE=Path(__file__).with_name("p26_joint.cpp")
CODE={f.name:digest(f) for f in (SOURCE,Path(__file__),pc.HERE/"p11_step.cpp")}


@lru_cache(None)
def library(root):
    so=root/"p26_joint.so"
    tag=so.with_suffix(".json")
    if not so.exists():
        subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-fopenmp","-shared","-fPIC",
                        "-I",str(pc.HERE),str(SOURCE),"-o",str(so)],check=True)
        store_json(tag,CODE)
    assert json.loads(tag.read_text())==CODE
    lib=ct.CDLL(str(so.resolve()))
    lib.profile26.argtypes=[ct.c_int]+[ct.c_void_p]*4
    lib.profile26.restype=None
    lib.path26.argtypes=[ct.c_int]*4+[ct.c_void_p]*8
    lib.path26.restype=None
    return lib


def profiles(root,a):
    n=len(a["p"])
    rx=np.ascontiguousarray(a["rx"],dtype=float)
    p=np.ascontiguousarray(a["p"],dtype=float)
    extra=np.empty((n,4,16))
    ev=np.empty((n,8,5))
    assert p.shape==(n,4,16) and rx.shape==(n,240,8)
    assert np.isin(p[:,:,7],[1.,2.,3.,4.]).all() and (rx[:,:,3]>=0).all()
    assert np.isfinite(p).all() and np.isfinite(rx).all()
    library(root).profile26(n,*(z.ctypes.data for z in [rx,p,extra,ev]))
    assert (extra[:,:,7]==np.arange(1,5)).all() and np.isfinite(ev).all()
    assert (ev[:,4:,0].min(1)<=ev[:,:4,0].min(1)+1e-7).all()
    return extra,ev


def branch(root,u,par,plan,gain,step=1,old=None,flags=0):
    n,k,_=par.shape
    assert n>0 and k>0 and step in [1,5] and flags in [0,1,2]
    before=old if old is not None else par
    assert not flags or old is not None
    args=[np.ascontiguousarray(z,dtype=float) for z in [u,par,plan,gain,before]]
    assert [v.shape for v in args]==[(n,240),(n,k,16),(n,7,200),(n,7),(n,k,16)]
    for v in [args[1],args[-1]]:
        assert np.isin(v[...,7],[1.,2.,3.,4.]).all() and (v[...,[1,4,5,10,11,12,15]]>0).all()
    assert all(np.isfinite(v).all() for v in args)
    out=np.empty((n,k,7,200//step,3,4))
    state=np.empty((n,k,19))
    active=np.empty((n,k,4))
    library(root).path26(n,k,step,flags,*(v.ctypes.data for v in [*args,out,state,active]))
    assert np.isfinite(out).all() and np.isfinite(state).all()
    return out[...,0].copy(),out[...,1:].copy(),state,active


def read(root,split,start):
    src=root/split/f"batch_{start:04}.npz"
    meta=json.loads(src.with_suffix(".json").read_text())
    assert digest(src)==meta["sha"]
    if split=="fresh":
        assert meta["cfg"]["seed"]==ROOTS[split] and meta["cfg"]["steps"]==64
    else:
        assert split=="train" and meta["cfg"]["level"]=="L2"
    with np.load(src,allow_pickle=False) as f:
        assert set(f.files)=={"rx","p","w","info","raw_info","plan","gain","ref"}
        a={k:f[k] for k in f.files}
    return a,meta


def labels(root,split,start):
    lab=root/split/f"labels_{start:04}.npz"
    meta=json.loads((root/split/f"batch_{start:04}.json").read_text())
    assert digest(lab)==meta["target"]
    with np.load(lab,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["key"],[[ROOTS[split],j,h,v] for j in range(start,start+32)
                                                 for h in range(2) for v in range(4)])
        return {k:f[k] for k in ("y","theta","score")}


def test(root):
    a,_=read(root,"train",0)
    sl=slice(0,6)
    p,h,m,g=[a[k][sl].copy() for k in ("p","rx","plan","gain")]
    lib=pc.native(root/"train")
    x,_=reconstruct(lib,h,p)
    tr,_,q=integrate(lib,x.reshape(-1,19),p.reshape(-1,16),m.repeat(4,0),g.repeat(4,0))
    gap=p[:,:,6].reshape(-1,1,1)
    twist=tr[...,0]-tr[...,2]
    eng=np.where(gap>0,np.tanh(twist/gap.clip(1.e-15)),1.)
    tau=160.*(twist-gap*eng)+.28*eng**2*(tr[...,5]-tr[...,8])
    ref=np.stack([q,tr[...,1],tau],axis=-1).reshape(len(p),4,7,200,3)
    y,_,z,_=branch(root,h[:,:,0],p,m,g)
    print("P11 parity",abs(y-ref).max(),abs(z-x).max(),flush=True)
    np.testing.assert_allclose(y,ref,rtol=1e-8,atol=1e-9)
    np.testing.assert_allclose(z,x,rtol=1e-8,atol=1e-9)
    ix=[0,4,6,5,1,3,2]
    yy=branch(root,h[:,:,0],p,m[:,ix],g[:,ix],5)[0]
    np.testing.assert_array_equal(yy,y[:,:,ix,::5])
    suffix=m.copy();suffix[:,:,122:]+=.1
    yy=branch(root,h[:,:,0],p,suffix,g)[0]
    np.testing.assert_array_equal(yy[:,:,:,:122],y[:,:,:,:122])
    # Smooth interior away from switching boundaries. Test each channel and coordinate.
    p[:,:,10:13]=[.37219,7.3326,2135.193]
    _,d,_,_=branch(root,h[:,:,0],p,m,g)
    for j in range(3):
        def side(eps):
            t=p.copy()
            if j: t[:,:,10+j]*=np.exp(eps)
            else: t[:,:,10]+=eps
            return branch(root,h[:,:,0],t,m,g)[0]
        step=1.e-7
        numeric=(side(step)-side(-step))/(2*step)
        # Piecewise laws may switch for large perturbations. Check whole-path norms.
        num=np.sqrt(np.sum((numeric-d[...,j])**2,axis=(2,3)))
        den=np.sqrt(np.sum(numeric**2,axis=(2,3)))+1.e-6
        ratio=num/den
        print("VJP coordinate",j,"median",np.median(ratio),"p95",np.quantile(ratio,.95),
              "above .001",np.sum(ratio>.001),ratio.size,flush=True)
        assert np.median(ratio)<1.e-5 and (ratio<.001).mean()>.9
    a1={k:v[sl] for k,v in a.items() if k in ("p","rx")}
    first,ev=profiles(root,a1)
    second,_=profiles(root,dict(a1,plan=np.full_like(m,np.nan),gain=np.full_like(g,np.nan)))
    np.testing.assert_array_equal(first,second)
    print("PASS causal profiles, suffix, action permutation and physical gradients",flush=True)


def prepare(arg):
    root,split,start=arg
    a,r=read(root,split,start)
    path=root/"bank"/f"{split}_{start:04}.npz"
    meta=path.with_suffix(".json")
    setup=dict(code=CODE,source=r["sha"],start=start,split=split)
    if meta.exists():
        assert json.loads(meta.read_text())==dict(setup=setup,sha=digest(path))
        return start
    proposed,res=profiles(root,a)
    np.savez_compressed(path,extra=proposed,errors=res)
    store_json(meta,dict(setup=setup,sha=digest(path)))
    print("profile",split,start,flush=True)
    return start


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--test",action="store_true")
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--split",choices=["train","fresh","all"],default="all")
    a=cli.parse_args()
    (a.root/"bank").mkdir(exist_ok=True,parents=True)
    library(a.root)
    if a.test:
        test(a.root)
    else:
        tasks=[(a.root,s,j) for s,n in [("train",1024),("fresh",256)] if a.split in ("all",s)
               for j in range(0,n,32)]
        with ProcessPoolExecutor(a.jobs) as pool:
            assert list(pool.map(prepare,tasks))==[item[2] for item in tasks]
        print("PASS joint profiles",len(tasks))
