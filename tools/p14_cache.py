"""Same 200-slot GN4 and command commitment with a measured bank precomputation."""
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
from p13_runtime import B,FLAGS
from p14_data import SPLITS,CPP,encode

ROOT_SEED=14121654
DEST=r.WORK/"bank"
HEADER=r.HEAD.parent/"p14_cache/p11_step.cpp"
ARMS=("gn","fork","plain","gru")
ORIGINAL=r.issue_plan


def signature():
    return {p.name:r.fam.digest(p) for p in (Path(__file__),r.HEAD,HEADER,CPP,Path(r.__file__),
             r.HEAD.with_name("p13_core.cpp"),r.HEAD.with_name("p12_core.cpp"))}


def build():
    dest=DEST/"build"
    dest.mkdir(parents=True,exist_ok=True)
    name=hashlib.sha256(json.dumps([signature(),r.fam.digest(r.fam.SRC),FLAGS]).encode()).hexdigest()[:16]
    file=dest/f"prep_{name}.so"
    if not file.exists():
        tmp=file.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++",*FLAGS,"-I",str(HEADER.parent),"-I",str(r.ROOT/"tools"),
                        str(r.HEAD),"-o",str(tmp)],check=True)
        tmp.replace(file)
    lib=ct.CDLL(str(file))
    lib.p14_prime.argtypes=[ct.c_void_p,ct.c_void_p]
    lib.p14_prime.restype=None
    lib.p14_disarm.argtypes=[]
    lib.p14_disarm.restype=None
    lib.p14_cache_state.argtypes=[]
    lib.p14_cache_state.restype=ct.c_int
    ref=r.module()
    for k in ("p14_select","p14_batch"):
        getattr(lib,k).argtypes=getattr(ref,k).argtypes
        getattr(lib,k).restype=getattr(ref,k).restype
    return lib


def prime(lib,past,committed):
    # No access to observations for slots 177..199 at this time.
    u=np.concatenate((past[:,0],committed[:200-r.LOCK])).astype(np.float64)
    assert u.shape==(200,) and np.isfinite(u).all()
    lib.p14_prime(B.ctypes.data,u.ctypes.data)


def check():
    lib=build()
    e=r.make_engine(lib)
    old=r.make_engine(r.module())
    d,u=r.source("eval",0,4)
    hits,miss=0,0
    for i in range(32):
        obj=r.plant(d,i,14121652)
        last,rx=0,d["rx"][i,200:]
        with r.context(e,d,i,u[i,200:]) as a,r.context(old,d,i,u[i,200:]) as b:
            prime(lib,d["rx"][i,:177],u[i,177:])
            for k,t in enumerate(r.TICKS):
                for m in (a,b):
                    m.prepare(t,last)
                    m.update(rx)
                assert a.pair==b.pair and a.backup==b.backup
                fa,fb=a.features(),b.features()
                for name in ("weight","params","state","base","raw_cost","innovation"):
                    np.testing.assert_array_equal(fa[name],fb[name])
                assert lib.p14_cache_state()==2
                last=a.pair//7
                rx,_=obj.step(last)
            hits+=1
        wrong=u[i,177:].copy()
        wrong[1]+=.001
        prime(lib,d["rx"][i,:177],wrong)
        with r.context(e,d,i,u[i,200:]) as a:
            a.reserve(0,0)
            assert lib.p14_cache_state()==-1
            miss+=1
    r.record(DEST/"checked.json",dict(sig=signature(),hits=hits,miss=miss,ticks=384,exit=0))
    print("PASS preloaded, mismatched and exactly matched all steps",hits,miss,flush=True)


def run(shard):
    lib=build()
    assert json.loads((DEST/"checked.json").read_text())==dict(sig=signature(),hits=32,miss=32,ticks=384,exit=0)
    e=r.make_engine(lib)
    r.fam._LIB=e.lib.rollout
    models={k:r.Native(lib,k,5101,r.WORK/"exact") for k in ARMS[1:]}
    cfg=dict(code=signature(),shard=shard,cut=200,seed=5101,methods=list(ARMS),hardware=False,
             parents=32,root=ROOT_SEED,threads=os.environ.get("OMP_THREAD_LIMIT","4"),
             models={k:m.sha for k,m in models.items()})
    folder=DEST/str(shard)
    with r.locked(folder),patch.dict(SPLITS,{"eval":(ROOT_SEED,32)}):
        d,u=r.source("eval",8*shard,8)
        def score(i,j):
            lib.p14_disarm()
            measured=[]
            def register(past,committed,*args):
                slots=ORIGINAL(past,committed,*args)
                if j>=4:
                    start=perf_counter_ns()
                    prime(lib,past,committed)
                    measured.append(perf_counter_ns()-start)
                return slots
            with patch.object(r,"issue_plan",register):
                trace,y=r.paced(e,d,i,u[i],models,ROOT_SEED,r.NAMES.index(ARMS[j%4]))
            assert lib.p14_cache_state()==(2 if j>=4 else 0)
            return trace,y,measured[0] if measured else 0
        for j in range(8):
            score(0,j)
        for offset in range(0,64,8):
            first=shard*64+offset
            path=folder/f"block_{first:03d}.npz"
            marker=path.with_suffix(".done")
            tag=dict(config=cfg,first=first,exit=0)
            if marker.exists():
                assert json.loads(marker.read_text())==dict(tag,sha=r.fam.digest(path))
                continue
            runs=[]
            for i in range(offset,offset+8):
                r.record(folder/"heartbeat.json",dict(row=64*shard+i,updated=r.now()))
                order=np.random.default_rng([14121699,64*shard+i]).permutation(8)
                observed={j:score(i,j) for j in order}
                runs.append(tuple(map(np.stack,zip(*(observed[j] for j in range(8))))))
            trace,y,fill=map(np.stack,zip(*runs))
            raw={k:d[k][offset:offset+8] for k in ("parent","plan","gain","rx","ref","params","cut")}
            r.confirm(raw,trace,y)
            rms=np.sqrt(((y-raw["ref"][:,None])**2).mean(-1))*1000.
            np.savez(path,trace=trace,rms=rms,y=y,ref=raw["ref"],fill=fill)
            r.record(marker,dict(tag,sha=r.fam.digest(path)))
            print(shard,first+8,"checked",rms.size,flush=True)
        r.record(folder/"final.done",dict(config=cfg,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","0","1","2","3"))
    a=cli.parse_args().action
    if a=="check":
        check()
    else:
        run(int(a))
