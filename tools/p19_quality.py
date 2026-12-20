"""Numerical stability audit with common commands. No fitting or model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import json
import numpy as np
from p19_inputs import paths,verified
import p19_reference as r
import p19_bench as b


def summary(first,second,d):
    return r.sensitivity(d,first,second)


def flags(measures):
    # Post-hoc flags, not a deletion policy or an estimate of physical accuracy.
    return (measures["dq"]>.1) | (measures["di"]>.01) | (measures["dtau"]>.01)


def refine(job):
    root,split,start=job
    t=time.monotonic()
    folder,receipt=paths(root,split,start)
    path=folder/"quality.mat"
    record=folder/"quality.json"
    identity=dict(meta=b.digest(folder/"done.json"),audit=b.digest(Path(__file__)),code=r.code())
    if record.exists():
        b.require(json.loads(record.read_text())==dict(identity,sha=b.digest(path)),"audit mismatch")
        return
    b.require(receipt["identity"]["code"]==r.code(),"generator changed")
    model=r.build(root,True)
    d=b.batch(split,start)
    saved=verified(folder,receipt,"check")
    fine=b.simulate(model,d,16)
    finer=b.simulate(model,d,32)
    current=summary(fine,finer,d)
    initial={k:saved["fine_"+k] for k in ("dq","di","dtau")}
    check=flags(initial)|flags(current)
    refine_row=check.any(1)|(saved["fine_changed"].ravel()!=0)|(current["changed"]!=0)
    out={"sensitive8":flags(initial),"sensitive16":flags(current),"refine64":refine_row}
    out.update({"next_"+k:v for k,v in current.items()})
    if refine_row.any():
        part={k:v[refine_row] for k,v in d.items()}
        # Refine from the same initial state, including the full observation history.
        orig={k:v[refine_row] for k,v in finer.items()}
        ultra=b.simulate(model,part,64)
        samples=summary(orig,ultra,part)
        for k,v in samples.items():
            a=np.full((len(refine_row),*v.shape[1:]),np.nan)
            a[refine_row]=v
            out["last_"+k]=a
    b.save(path,out)
    b.store_json(record,dict(identity,sha=b.digest(path)))
    print(split,start,int(check.sum()),round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,default=b.DEFAULT)
    cli.add_argument("--workers",type=int,choices=range(1,13),default=6)
    args=cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(refine,[(args.root,k,i) for k,i in b.jobs()]))
    print("PASS numerical sensitivity",len(b.jobs()))
