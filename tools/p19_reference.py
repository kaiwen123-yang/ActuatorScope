"""Build the independent RK4 benchmark and compare simulation step sizes."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess
import time
import numpy as np
import p19_bench as b

VERSION="P19-RK4-8-v1"
STEPS=8
SOURCE=Path(__file__).with_suffix(".cpp")


def code():
    return {**b.source(),**{p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                           for p in (SOURCE,Path(__file__))}}


@lru_cache(None)
def build(root,digital=False):
    folder=root/"build"
    folder.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256(json.dumps([code(),b.FLAGS],sort_keys=True).encode()).hexdigest()[:16]
    path=folder/f"ref_{key}.so"
    if not path.exists():
        tmp=path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++",*b.FLAGS,str(SOURCE),"-o",str(tmp)],check=True)
        tmp.replace(path)
    lib=ct.CDLL(str(path.resolve()))
    lib.axis19=lib.digital19 if digital else lib.analog19
    lib.axis19.argtypes=[ct.c_int]*4+[ct.c_void_p]*9
    lib.axis19.restype=None
    return lib


def sensitivity(d,first,second):
    y,z=first["y"],second["y"]
    err=np.sqrt(np.mean((y-z)**2,axis=2))
    ref=d["ref"][:,None]
    a=np.sqrt(np.mean((y[:,:,:,4]-ref)**2,axis=2)).argmin(1)
    c=np.sqrt(np.mean((z[:,:,:,4]-ref)**2,axis=2))
    return dict(dq=err[:,:,4]*1000.,di=err[:,:,2],dtau=err[:,:,3],
                changed=(a!=c.argmin(1)).astype(np.uint8),
                regret=1000*(c[np.arange(len(a)),a]-c.min(1)))


def block(args):
    root,split,start,digital=args
    engine=build(root,digital)
    dest=root/split/f"{start:04d}"
    dest.mkdir(parents=True,exist_ok=True)
    meta=dest/"done.json"
    spec=dict(version=VERSION,code=code(),seed=b.SEEDS[split][0],split=split,
              first=start,parents=b.BLOCK,steps=STEPS,digital=digital)
    if meta.exists():
        record=json.loads(meta.read_text())
        b.require(record["identity"]==spec,"stale shard")
        for name in ("inputs","labels","check"):
            b.require(record[name]==b.digest(dest/(name+".mat")),"bad digest")
        return "reused"
    lock=dest/".writing"
    lock.mkdir()
    t=time.monotonic()
    try:
        d=b.batch(split,start)
        tr=b.simulate(engine,d,STEPS)
        fine=b.simulate(engine,d,16)
        old=b.simulate(b.engine(root),d,4)
        # Separate the integration method and the T1 feedback quantization.
        analog=b.simulate(build(root,False),d,STEPS) if digital else tr
        scores={}
        for tag,s1,s2 in (("old",old,analog),("feedback",analog,tr),("fine",tr,fine)):
            for k,val in sensitivity(d,s1,s2).items():
                scores[tag+"_"+k]=val
        pub={k:d[k] for k in ("u","plan","gain","ref","key")}
        pub.update(b.sensors(d,tr))
        pub["feedback_step"]=np.array([[.0001 if digital else 0.]])
        lab={k:d[k] for k in ("params","mech","external","category","key")}
        lab.update(tr)
        lab["rksteps"]=np.array([[STEPS]],dtype=np.int32)
        data=dict(identity=spec)
        for name,values in (("inputs",pub),("labels",lab),("check",scores)):
            f=dest/(name+".mat")
            b.save(f,values)
            data[name]=b.digest(f)
        b.store_json(meta,data)
    finally:
        lock.rmdir()
    print(split,start,"PASS",round(time.monotonic()-t,2),flush=True)
    return "built"


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,default=b.DEFAULT)
    cli.add_argument("--workers",type=int,default=6,choices=range(1,13))
    cli.add_argument("--analog",action="store_true",help="separate control, distinct output tree")
    cli.add_argument("--pilot",action="store_true")
    args=cli.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    build(args.root,False)
    b.engine(args.root)
    jobs=b.jobs()[:4] if args.pilot else b.jobs()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result=list(pool.map(block,[(args.root,s,i,not args.analog) for s,i in jobs]))
    print("PASS",len(result),"shards",result.count("reused"),"reused")
