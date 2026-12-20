"""Mechanistic check on previously opened P26 roots only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,ctypes as ct,subprocess
import numpy as np
import p26_core as core
from p26_model import batch
from p21_cache import HERE
from p27_cross import PANELS
from p19_bench import store_json,digest
SRC=Path(__file__).with_suffix(".cpp")


def check_recurrence():
    # Check against matrix products for many arbitrary strings, including V-only resets.
    rng=np.random.default_rng(23)
    m=np.array([[[0.,0.],[-1.,0.]],[[1.,0.],[0.,0.]],[[1.,1.],[0.,1.]]])
    for _ in range(100):
        codes=rng.integers(0,3,60)
        brute=0.; peak=0.; x=v=0.
        for i,k in enumerate(codes):
            if k==0:
                v=max(1.,x);x=0.
                z=np.array([1.,0.])
                for other in codes[i:]:
                    z=m[other]@z
                    brute=max(brute,abs(z[0]))
            elif k==1:v=0.
            else:x+=v
            peak=max(peak,x)
        assert peak==brute
    print("PASS 100 mode strings vs exhaustive conditional products")


def run(arg):
    x,out,panel=arg
    root=x/PANELS[panel]
    lib=ct.CDLL(str((out/"gain.so").resolve()))
    lib.gain27.argtypes=[ct.c_int]+[ct.c_void_p]*5
    lib.gain27.restype=ct.c_int
    core.ROOTS["fresh"]=26122002 if panel<2 else 26122003
    rows=[]
    for j in range(0,256,32):
        a=batch(root,"fresh",j)
        y=np.empty((256,4,7,7))
        src=[np.ascontiguousarray(v,dtype=float) for v in (a["rx"][:,:,0],a["extra"],a["plan"],a["gain"])]
        assert [v.shape for v in src]==[(256,240),(256,4,16),(256,7,200),(256,7)]
        assert np.isin(src[1][:,:,7],[1,2,3,4]).all()
        assert lib.gain27(256,*(v.ctypes.data for v in [*src,y]))==0
        assert np.isfinite(y).all()
        rows.append(np.column_stack([y[:,:,:,c].max((1,2)) for c in (0,1,2)]+
                   [y[:,:,:,c].mean((1,2)) for c in (3,4)]+[y[:,:,:,5].min((1,2))]))
    return np.concatenate(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("x",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    check_recurrence()
    subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-shared","-fopenmp","-fPIC",
                    "-I",str(HERE),str(SRC),"-o",str(a.out/"gain.so")],check=True)
    with ProcessPoolExecutor(3) as pool:
        x=np.stack(list(pool.map(run,[(a.x,a.out,i) for i in range(3)])))
    file=a.out/"p27_gain.npz"
    np.savez_compressed(file,values=x)
    store_json(file.with_suffix(".json"),dict(code={p.name:digest(p) for p in (Path(__file__),SRC)},
               source=digest(HERE/"p11_step.cpp"),sha=digest(file),old=True,panels=list(PANELS)))
    print("PASS",x.shape)
