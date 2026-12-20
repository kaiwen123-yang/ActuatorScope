"""Single-axis final fixed-step benchmark. All rows get RK4/64 and an RK4/128 audit."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import p19_bench as b
import p19_reference as r
import p19_diagnostics as diag

VERSION="P19-RK4-64-v1"


def signature():
    return {**r.code(),**{p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                          for p in (Path(__file__),Path(diag.__file__))}}


def spec(split,first):
    return dict(version=VERSION,code=signature(),seed=b.SEEDS[split][0],split=split,
                first=first,parents=b.BLOCK,steps=64,check_steps=128,digital=True)


def block(args):
    root,split,first=args
    dest=root/split/f"{first:04d}"
    dest.mkdir(parents=True,exist_ok=True)
    info=spec(split,first)
    meta=dest/"done.json"
    if meta.exists():
        m=json.loads(meta.read_text())
        b.require(m["identity"]==info,"changed configuration")
        for name in ("inputs","labels","check"):
            b.require(b.digest(dest/(name+".mat"))==m[name],"digest mismatch")
        return "reused"
    lock=dest/".writing"
    lock.mkdir()
    t=time.monotonic()
    try:
        model=r.build(root,True)
        d=b.batch(split,first)
        tr=b.simulate(model,d,64)
        finer=diag.extended(model,d,128)
        control=b.simulate(model,d,8)
        old=b.simulate(b.engine(root),d,4)
        analog=b.simulate(r.build(root,False),d,8)
        quality={}
        # old -> analog RK4/8 -> digital RK4/8 -> digital RK4/64 -> digital RK4/128.
        for name,a,c in (("solver",old,analog),("feedback",analog,control),
                         ("upgrade",control,tr),("reference",tr,finer)):
            for k,v in r.sensitivity(d,a,c).items():
                quality[name+"_"+k]=v
        pub={k:d[k] for k in ("u","plan","gain","ref","key")}
        pub.update(b.sensors(d,tr))
        pub["feedback_step"]=np.array([[.0001]])
        lab={k:d[k] for k in ("params","mech","external","category","key")}
        lab.update(tr)
        lab["rksteps"]=np.array([[64]],np.int32)
        receipt=dict(identity=info)
        for name,values in (("inputs",pub),("labels",lab),("check",quality)):
            f=dest/(name+".mat")
            b.save(f,values)
            receipt[name]=b.digest(f)
        b.store_json(meta,receipt)
    finally:
        lock.rmdir()
    print(split,first,"PASS",round(time.monotonic()-t,2),flush=True)
    return "built"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--workers",type=int,choices=range(1,13),default=6)
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    r.build(args.root,True)
    b.engine(args.root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(block,[(args.root,k,i) for k,i in b.jobs()]))
    print("PASS",len(results),"shards",results.count("reused"),"reused")
