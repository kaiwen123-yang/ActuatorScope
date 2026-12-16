"""Single-core vector experiment. Same information, plans and time budget as p14_runner."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns
from unittest.mock import patch
import numpy as np
import p14_runner as r
from p14_native import module,HEAD
from p14_data import WORK,ROOT,CPP,TICKS,context,encode,fam,record

VECTOR=HEAD.parent/"p14_vec/p11_step.cpp"
FLAGS=["-O3","-std=c++17","-ffp-contract=off","-fPIC","-shared","-mavx512f","-fno-math-errno"]
DEST=WORK/"vector"


def signature():
    return dict(driver=fam.digest(Path(__file__)),integrator=fam.digest(VECTOR),flags=FLAGS)


def vector():
    if "avx512f" not in Path("/proc/cpuinfo").read_text():
        raise RuntimeError("AVX-512F unavailable; run original controller instead")
    path=DEST/"build"
    path.mkdir(exist_ok=True,parents=True)
    source=[HEAD,CPP,HEAD.with_name("p13_core.cpp"),HEAD.with_name("p12_core.cpp"),fam.SRC]
    key=hashlib.sha256((json.dumps(signature())+"".join(fam.digest(p) for p in source)).encode()).hexdigest()
    file=path/(key[:16]+".so")
    if not file.exists():
        tmp=file.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++",*FLAGS,"-I",str(VECTOR.parent),"-I",str(ROOT/"tools"),str(HEAD),"-o",str(tmp)],check=True)
        tmp.replace(file)
    lib=ct.CDLL(str(file))
    assert lib.p14_vector_lanes()==8
    ref=module()
    for key in ("p14_select","p14_batch","p14_inputs","p14_finite"):
        f=getattr(lib,key)
        f.argtypes=getattr(ref,key).argtypes
        f.restype=getattr(ref,key).restype
    return lib


def check():
    a=r.make_engine(module())
    b=r.make_engine(vector())
    d,u=r.source("eval",0,4)
    rng=np.random.default_rng(14121691)
    counts=0
    for n in (1,7,8,9,32):
        for branches in (1,3,7):
            x=d["cut"][:n]
            ps=d["params"][:n]
            signals=rng.uniform(-.32,.32,size=(n,branches,200))
            gains=d["gain"][:n,:branches]
            fam._LIB=a.lib.rollout
            y=fam.simulate(x,ps,signals,gains,True)
            fam._LIB=b.lib.rollout
            v=fam.simulate(x,ps,signals,gains,True)
            for before,after in zip(y,v):
                np.testing.assert_array_equal(before,after)
            counts+=n*branches
    print("PASS scalar and vector raw segments",counts,flush=True)
    stats=[]
    for i in range(32):
        obj=r.plant(d,i,14121652)
        last,rx=0,d["rx"][i,200:]
        with context(a,d,i,u[i,200:]) as left,context(b,d,i,u[i,200:]) as right:
            for k,t in enumerate(TICKS):
                times=[]
                for m in (left,right):
                    start=perf_counter_ns()
                    m.prepare(t,last)
                    m.update(rx)
                    times.append(perf_counter_ns()-start)
                stats.append(times)
                assert left.pair==right.pair and left.backup==right.backup
                lf,rf=left.features(),right.features()
                for field in ("params","state","weight","innovation","base","cost"):
                    np.testing.assert_array_equal(lf[field],rf[field],err_msg=field)
                last=left.pair//7
                fam._LIB=a.lib.rollout
                rx,_=obj.step(last)
    elapsed=np.asarray(stats).reshape(32,12,2)/1.e6
    result=dict(code=signature(),segments=counts,comparisons=len(stats),branches=len(stats)*4*49,
                first_ms=np.quantile(elapsed[:,0],[.5,.99],axis=0).tolist(),
                later_ms=np.quantile(elapsed[:,1:],[.5,.99],axis=(0,1)).tolist(),exit=0)
    record(DEST/"match.json",result)
    print(result)


def run(version,shard):
    receipt=json.loads((DEST/"match.json").read_text())
    assert receipt["code"]==signature() and receipt["exit"]==0
    class Layout:
        def __truediv__(self,name):
            return (DEST if name=="runs" else WORK)/name
    orig_config=r.config
    old_engine=r.make_engine
    def bound(lib):
        e=old_engine(lib)
        e.mapping=lib
        return e
    with patch.multiple(r,WORK=Layout(),module=vector,make_engine=bound,
                        config=lambda split:dict(orig_config(split),vector=signature())):
        r.run(version,"paced",shard,4,False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","approx","exact"))
    cli.add_argument("shard",nargs="?",type=int,choices=range(4))
    opt=cli.parse_args()
    if opt.action=="check":
        check()
    else:
        run(opt.action,opt.shard)
