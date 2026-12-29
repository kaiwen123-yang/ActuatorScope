"""Feedback-rate sensitivity and paired parent statistics for B18. Simulation only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import numpy as np
from handover39 import COUNT, SENSORS, METHODS, STEPS, START, PERIOD, simulate, measures, table


def check(i):
    out=[]
    spot=[]
    for rate in (.06,.14,.3,.55,.9):
        for mode in SENSORS:
            for released in (False,True):
                prev=None
                for kind in ("feedback","freeze","update"):
                    z=simulate(i,released,mode,kind,rate=rate)
                    if kind=="freeze":
                        prev=z
                    if kind=="update":
                        np.testing.assert_array_equal(prev[1][:START],z[1][:START])
                    for period,cut in (("after",START),("all",0)):
                        m=measures(z,cut,STEPS)
                        out.append(dict(parent=i,rate=rate,mode=mode,period=period,
                                        suffix="handover" if released else "carry",method=kind,
                                        **{k:m[k]for k in ("force_rms_N","lateral_rms_mm","peak_abs_N",
                                            "force_peak_N","unloaded_ms","saturated_ms","whole_run_clips")}))
                    if i==0 and rate==.14 and released and mode=="normal" and kind!="feedback":
                        for t in range(START-100,STEPS,PERIOD):
                            f,goal,load,est,seen,_=z[0][t]
                            spot.append(dict(method=kind,t_ms=t,load_N=load,estimated_N=est,force_N=f,goal_N=goal,
                                **{f"ref{j+1}_rad":z[1][t,j] for j in range(6)}))
    return out,spot


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def verdict(source):
    rng=np.random.default_rng(3918)
    ids=rng.integers(COUNT,size=(10000,COUNT))
    fields=("force_rms_N","lateral_rms_mm","force_peak_N","peak_abs_N","unloaded_ms")
    burden=[k for k in source[0] if k.startswith(("shaft_","current_"))]
    assert len(burden)==24
    for mode in SENSORS:
        for suffix in ("carry","handover"):
            for period in ("after","all","taken"):
                def collect(kind):
                    rows=[q for q in source if (q["mode"],q["suffix"],q["period"],q["method"])==
                          (mode,suffix,period,kind)]
                    assert [int(r["parent"]) for r in rows] == list(range(COUNT))
                    return np.array([[float(r[k])for k in (*fields,*burden)] for r in rows])
                u=collect("update")
                for ref in ("freeze","feedback","label","privileged"):
                    x=collect(ref)
                    if period=="taken" and ref=="freeze":
                        np.testing.assert_array_equal(x,u)
                    d=u-x
                    ci=np.percentile(d[ids,:len(fields)].mean(1),[2.5,97.5],axis=0)
                    stuff={}
                    for j,f in enumerate(fields):
                        stuff.update({f+"_mean":u[:,j].mean(),f+"_ref":x[:,j].mean(),
                                      f+"_diff":d[:,j].mean(),f+"_low":ci[0,j],f+"_high":ci[1,j],
                                      f+"_lower":int(np.sum(d[:,j]<0))})
                    bp=x[:,len(fields):]
                    du=d[:,len(fields):]
                    yield dict(mode=mode,suffix=suffix,period=period,ref=ref,
                               any_increase=int(np.sum(np.any(du>1e-7,1))),
                               above_five_pct=int(np.sum(np.any(du>bp*.05+1e-7,1))),**stuff)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("main",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    assert __debug__ and 1<=a.workers<=16
    source=read(a.main/"handover_runs.csv")
    assert len(source)==1440
    rows=[]
    acts=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for i,(values,points) in enumerate(pool.map(check,range(COUNT))):
            rows.extend(values)
            acts.extend(points)
            print(i+1,len(rows),flush=True)
    assert len(rows)==2880 and len(acts)==60
    keys=("parent","mode","suffix","period","method")
    before={tuple(str(q[k])for k in keys):q for q in source}
    for q in rows:
        if q["rate"]==.14:
            ref=before[tuple(str(q[k])for k in keys)]
            for k in ("force_rms_N","lateral_rms_mm","peak_abs_N","force_peak_N","unloaded_ms"):
                np.testing.assert_allclose(q[k],float(ref[k]),rtol=0.,atol=1e-10)
    table(a.out,"handover_delta.csv",list(verdict(source)))
    table(a.out,"handover_rates.csv",rows)
    table(a.out,"handover_action.csv",acts)
    print("All .14 measurements matched",len(rows))
