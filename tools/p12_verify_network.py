"""Check P12 model locks and reaggregate public parent contrasts without torch."""
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np

from p12_gate import ROOT,table

R = ROOT/"results"


def read(key):
    with (R/f"p12_{key}.csv").open(encoding="utf-8-sig",newline="") as f:
        data = list(csv.DictReader(f))
    assert not any(None in x or None in x.values() for x in data)
    return data


def run():
    registry = json.loads((R/"p12_model_lock.json").read_text())["models"]
    models = {d["model"] for d in registry}
    assert len(models)==12 and len(registry)==36
    assert all(len({r["sample"] for r in registry if r["seed"]==s})==1 for s in (5101,5102,5103))
    curves = read("neural_learning")
    assert len(curves)==720
    predictions = read("transfer_lock")
    assert len(predictions)==108
    for d in registry:
        select = lambda x:x["model"]==d["model"] and int(x["seed"])==d["seed"]
        records = [x for x in curves if select(x)]
        assert [int(x["step"]) for x in records]==list(range(128,2561,128))
        assert all(np.isfinite(float(x["gradient"])) and int(x["parameters"])>0 for x in records)
        matches = [x for x in predictions if select(x)]
        assert sorted(int(x["lag_ms"]) for x in matches)==[0,16,24]
        assert all(x["weights"]==d["last"] for x in matches)
    findings = []
    for kind,stage,lag in (("neural","final",0),("neural","preselected",0),
                          ("transfer","final",0),("transfer","final",16),("transfer","final",24)):
        choose = lambda d:d["stage"]==stage and int(d["lag_ms"])==lag
        parents = [r for r in read(kind+"_parents") if choose(r)]
        summary = [r for r in read(kind+"_summary") if choose(r) and r["task"]=="0"]
        pairs = [r for r in read(kind+"_pairs") if choose(r) and r["task"]=="0"]
        a,b = (512,640) if kind=="neural" else (1024,1536)
        assert [int(r["parent"]) for r in parents]==list(range(a,b))
        n = len(parents)
        draws = np.random.default_rng(111217).integers(n,size=(10000,n))
        freq = np.bincount((draws+n*np.arange(10000)[:,None]).ravel(),minlength=draws.size).reshape(draws.shape)/n
        for k in ("position","effect","regret","mean_path_regret"):
            values = {m:np.array([float(x[m+"_"+k]) for x in parents])
                      for m in sorted({s["model"] for s in summary})}
            for m,v in values.items():
                ref = next(x for x in pairs if x["baseline"]==m and x["metric"]==k)
                np.testing.assert_allclose(v.mean(),mean(float(x[k]) for x in summary if x["model"]==m),atol=1e-7)
                diff = values["aligned"]-v
                lo,hi = np.quantile(freq@diff,[.025,.975])
                np.testing.assert_allclose([diff.mean(),lo,hi],[float(ref[c]) for c in ("change","lo","hi")],atol=2e-7)
                if m not in ("plain","old_prior","aligned","gru","cost4","G0","P11_preselected"):
                    continue
                z = values["signed"]-v
                lo,hi = np.quantile(freq@z,[.025,.975])
                findings.append(dict(panel=kind,stage=stage,lag_ms=lag,parents=n,metric=k,reference=m,
                         signed=values["signed"].mean(),baseline=v.mean(),change=z.mean(),lo=lo,hi=hi,
                         better=(z<-1e-8).sum(),worse=(z>1e-8).sum()))
        print(kind,stage,lag,n,"parents verified")
    return findings


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    assert __debug__
    r = run()
    if p.parse_args().write:
        table("signed_pairs",r)
    for stored,actual in zip(read("signed_pairs"),r,strict=True):
        for key,v in actual.items():
            if isinstance(v,str):
                assert stored[key]==v
            else:
                np.testing.assert_allclose(float(stored[key]),v,atol=2.e-7)
    print("verified 36 jobs, 720 checkpoints, 108 frozen outputs and",len(r),"signed contrasts")
