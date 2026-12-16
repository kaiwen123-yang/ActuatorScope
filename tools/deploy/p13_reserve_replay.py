"""Counterfactual only: preserve the original missed-deadline record.

No primary runtime or feedback is imputed after a missing output. Once
the original path ends, only the previously registered slots are used.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from p13_queue_score import get, rms
from p13_score import ROOT, open_run, replay
from study import atomic, csv_bytes, digest, encode

PREFIX="p13_control_shadow_"


def evaluate(run,book,q_done,engine):
    from p13_run import data,sim
    from p13_safequeue import issue_plan
    del engine  # the caller has bound sim._LIB to the matching compiled kernel
    cfg,x,y,h=open_run(run)
    schedule,t,_,receipt=get(book)
    assert cfg["input"]==schedule["input"] and cfg["cut"]==schedule["cut"]==200
    assert cfg["input"]==sim.digest(q_done if cfg["panel"]=="Q" else sim.WORK/"validation.npz")
    raw=data(cfg["panel"],cfg["parents"],177,q_done)
    ref=raw["ref"]
    n=len(ref)
    m=schedule["methods"].index("exact")
    j=schedule["profiles"].index("clock")
    values={k:t[:,m,j,0,z] for z,k in enumerate(schedule["fields"])}
    # A conditional timing assumption. The independently observed register
    # work must fit entirely between t=176 and t=200 for this comparison.
    lag=values["register_ns"]+values["arm_ns"]
    admissible=(lag<=24.e6)&(values["prebook"]>=0)
    available=values["prebook"].astype(int)
    for i in range(n):
        items=issue_plan(raw["rx"][i,:177],raw["committed"][i],raw["plan"][i],
                         raw["gain"][i],ref[i])
        assert len(items)==12 and all(slot.issue==k*17 and slot.index==available[i]
                                      for k,slot in enumerate(items))
    fixed=raw["labels"][np.arange(n),available]
    rows=[]
    for name in ("GN4_49","signed4_49"):
        col=cfg["methods"].index(name)
        ideal=y[:,col,cfg["profiles"].index("ideal")]
        for profile in ("clock","cap4"):
            pr=cfg["profiles"].index(profile)
            actual=y[:,col,pr]
            chosen=x[:,col,pr,:,cfg["fields"].index("action")]
            status=x[:,col,pr,:,cfg["fields"].index("status")]
            absent=(status==3).any(1)
            np.testing.assert_array_equal(absent,~np.isfinite(actual).all(1))
            first=np.where(absent,(status==3).argmax(1),12)
            original=np.arange(12)<first[:,None]
            fallback=np.where(original,chosen,available[:,None])
            assert np.isfinite(fallback).all()
            # Replay from the same hidden cut so the reserve sees the actual
            # prefix's integration state and queue, never a stored suffix.
            z=raw["cut"]
            trajectories=[]
            for k,s in enumerate(range(0,200,17)):
                picks=fallback[:,k].astype(int)
                plan=raw["plan"][np.arange(n),picks,s:s+17]
                gain=raw["gain"][np.arange(n),picks]
                response,end,_=sim.simulate(z,raw["params"],plan[:,None],gain[:,None])
                z=end[:,0]
                trajectories.append(response[:,0])
            out=np.concatenate(trajectories,axis=1)
            mask=np.isfinite(actual)
            np.testing.assert_array_equal(out[mask],actual[mask])
            assert replay(raw,fallback,out).all()
            keep=~absent|admissible
            total=rms(out-ref)
            scheduled=rms(fixed-ref)
            unlimited=rms(ideal-ref)
            for r in range(cfg["parents"]):
                sl=slice(8*r,8*r+8)
                rows.append(dict(panel=cfg["panel"],method=name,profile=profile,
                    parent=raw["parent"][8*r],prior_failures=int(absent[sl].sum()),
                    first_misses=int((first[sl]==0).sum()),max_registration_ms=lag[sl].max()/1e6,
                    missing=int((~keep[sl]).sum()),reserve_slots=int((~original[sl]).sum()),
                    shadow_mrad=total[sl].mean() if keep[sl].all() else "NA",
                    reserve_only=scheduled[sl].mean(),ideal=unlimited[sl].mean()))
    return rows,dict(panel=cfg["panel"],primary=h,registry=receipt)


def aggregate(rows):
    buckets={}
    for r in rows:
        buckets.setdefault((r["panel"],r["method"],r["profile"]),[]).append(r)
    summary=[]
    for (panel,method,profile),group in buckets.items():
        n=len(group)
        assert all(int(r["parent"])==i+(512 if panel=="V" else 0) for i,r in enumerate(group))
        def values(k):
            return np.array([float(r[k]) if r[k]!="NA" else np.nan for r in group])
        total=lambda k:int(values(k).sum())
        result=dict(panel=panel,method=method,profile=profile,parents=n,histories=n*8,
                    prior_failures=total("prior_failures"),first_misses=total("first_misses"),
                    missing=total("missing"),reserve_slots=total("reserve_slots"),
                    max_registration_ms=values("max_registration_ms").max(),
                    shadow_mrad="NA" if total("missing") else values("shadow_mrad").mean(),
                    reserve_only=values("reserve_only").mean(),ideal=values("ideal").mean())
        draws=np.random.default_rng(111217).integers(n,size=(10000,n))
        for key in ("ideal","reserve_only"):
            delta=values("shadow_mrad")-values(key)
            if np.isfinite(delta).all():
                avg=delta.mean()
                lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
            else:
                avg=lo=hi="NA"
            result.update({"delta_"+key:avg,"lo_"+key:lo,"hi_"+key:hi})
        summary.append(result)
    return summary


def build(args):
    from p13_runtime import Engine,sim
    args.out.mkdir(exist_ok=True,parents=True)
    engine=Engine(args.out/"build")
    sim._LIB=engine.lib.rollout
    rows,locks=[],[]
    for a,b in zip(args.runs,args.books,strict=True):
        values,tag=evaluate(a,b,args.q_done,engine)
        rows.extend(values)
        locks.append(tag)
    report=aggregate(rows)
    files={}
    for key,contents in (("parents",rows),("summary",report)):
        payload=csv_bytes(contents)
        files[key]=digest(payload)
        atomic(args.out/(PREFIX+key+".csv"),payload)
    atomic(args.out/(PREFIX+"receipt.json"),encode(dict(files=files,runs=locks)))


def check(out):
    meta=json.loads((out/(PREFIX+"receipt.json")).read_bytes())
    def read(tag):
        path=out/(PREFIX+tag+".csv")
        assert digest(path.read_bytes().replace(b"\r\n",b"\n"))==meta["files"][tag]
        with path.open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    rows=read("parents")
    for r,o in zip(aggregate(rows),read("summary"),strict=True):
        for k,v in r.items():
            if isinstance(v,str):
                assert o[k]==v
            else:
                np.testing.assert_allclose(v,float(o[k]),rtol=1.e-8,atol=1.e-8)
    print("PASS",len(rows),"parent rows. Conditional reserve scenario, not a measured rerun.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path)
    cli.add_argument("--books",nargs="+",type=Path)
    cli.add_argument("--q-done",type=Path)
    cli.add_argument("--out",type=Path,default=ROOT/"results")
    opts=cli.parse_args()
    if opts.runs:
        build(opts)
    check(opts.out)
