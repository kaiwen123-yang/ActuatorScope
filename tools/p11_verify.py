"""Audit the public P11 development reports. No model imports or hidden responses."""
import argparse
import csv
from pathlib import Path
import json
from collections import Counter
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results"
SEEDS = ("5101","5102","5103")


def read(key,n):
    with (RESULTS/("p11_"+key+".csv")).open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==n and all(None not in r and None not in r.values() for r in rows),key
    return rows


def one(rows,**fields):
    got = [r for r in rows if all(r[k]==str(v) for k,v in fields.items())]
    assert len(got)==1,fields
    return got[0]


def close(actual,expected):
    np.testing.assert_allclose(float(actual),float(expected),atol=1e-6,rtol=1e-7)


def group(steps):
    prefix = f"train{steps}_"
    locks = read(prefix+"lock",75)
    models = sorted({r["model"] for r in locks})
    keys = {(m,s) for m in models for s in SEEDS}
    assert len(models)==25 and keys=={(q["model"],q["seed"]) for q in locks}
    assert all(int(q["updates"])==steps for q in locks)
    assert len({q["inputs_sha"] for q in locks})==1
    for s in SEEDS:
        assert len({q["sample_sha"] for q in locks if q["seed"]==s})==1
    assert sum(x["calibration_sha"]!="NA" for x in locks)==18
    history = read(prefix+"curve",steps//500*75)
    curves = {(r["model"],r["seed"],int(r["step"])):r for r in history}
    assert len(curves)==len(history)
    for k in keys:
        def criterion(i):
            x = curves[k+(i,)]
            assert np.isfinite(float(x["gradient"])) and float(x["seconds"])>0
            return float(x["validation_mrad"])+1.5*float(x["delta_mrad"])
        best = min(range(500,steps+1,500),key=criterion)
        assert best==int(one(locks,model=k[0],seed=k[1])["best_step"]),k
    fallback = min(read(prefix+"fallback",11),key=lambda x:float(x["tracking_mrad"]))["model"]
    assert fallback=="G0"
    predictions = read(prefix+"models",440)
    assert len({x["model"] for x in predictions})==38
    for x in predictions:
        m,s,t = x["model"],x["seed"],x["task"]
        if s!="0":
            assert (m,s) in keys
        n = 32 if int(t) else 128
        assert int(x["parents"])==n and int(x["histories"])==8*n
        if t=="0":
            for k in ("position","effect","tracking","regret"):
                values = [float(one(predictions,model=m,seed=s,task=i)[k]) for i in range(1,5)]
                close(x[k],mean(values))
    parents = read(prefix+"parents",128)
    assert [int(r["parent"]) for r in parents]==list(range(512,640))
    pairs = read(prefix+"pairs",228)
    draws = np.random.default_rng(111217).integers(128,size=(10000,128))
    for m in ("G0","wide2","G4","static","gru","naid","transformer","fork"):
        for col in ("position","effect","regret"):
            vals = np.array([float(x[m+"_"+col]) for x in parents])
            ref = one(pairs,baseline=m,metric=col)
            close(vals.mean(),ref["reference"])
            delta = np.array([float(x["fork_"+col]) for x in parents])-vals
            close(delta.mean(),ref["change"])
            lo,hi = np.quantile(delta[draws].mean(1),[.025,.975])
            close(lo,ref["lo"])
            close(hi,ref["hi"])
    risk = read(prefix+"risk",142)
    for r in risk:
        assert int(r["cal_parents"])==int(r["validation_parents"])==128
        assert int(r["accepted"])+int(r["rejected"])==1024
        assert int(r["actual_switch"])<=int(r["rejected"])
        if int(r["accepted"])==0:
            assert r["conditional_regret_mrad"]==r["accepted_wrong"]=="NA"
            close(r["regret_mrad"],one(predictions,model=fallback,task=0)["regret"])
        if r["policy"]=="none":
            close(r["regret_mrad"],one(predictions,model=r["model"],seed=r["seed"],task=0)["regret"])
        else:
            assert int(r["rank"])==117
            close(int(r["covered_parents"])/128,r["coverage"])
    roll = read("control_rolling"+str(steps),75)
    proof = json.loads((RESULTS/f"p11_control_rolling{steps}_receipt.json").read_text())
    for m in ("fork","transformer"):
        for s in SEEDS:
            assert proof["checkpoints"][f"{m}_{s}"]==one(locks,model=m,seed=s)["weights_sha"]
            for i in range(5):
                close(one(roll,method=m,task=i,seed=s)["first"],
                      one(predictions,model=m,seed=s,task=i)["tracking"])
    cost = read("head_cost"+str(steps),100)
    for x in cost:
        assert int(x["timely"])+int(x["late"])==1024
        assert int(x["actual_switch"])<=int(x["late"])
        if x["head_budget_ms"]=="unlimited" and int(x["changed_cpu_gpu"])==0:
            close(x["tracking_mrad"],one(predictions,model=x["model"],seed=5101,task=0)["tracking"])
    print(steps,"steps: 75 jobs, 24 parent-level interval reconstructions, 142 risk rows,",
          "6 controller checkpoint hashes and 100 time budgets OK.")


def main(interim):
    for k in (["tasks_pilot","tasks"]):
        x = read(k,32)
        assert sum(r["joint"]=="pass" for r in x if r["firmware"]=="all")==0
    for x in read("bench_repeat",6):
        assert x["hardware_B"]=="NA"
    arm = read("arm_parents",384)
    assert sum(int(q["branches"]) for q in arm)==8064
    assert sum(int(q["exact_replays"]) for q in arm)==1152
    assert Counter(x["split"] for x in arm)["train"]==192
    group(2500)
    if not interim:
        group(20000)
        locks = read("train20000_lock",75)
        for row in read("training_audit",75):
            expected = one(locks,model=row["model"],seed=row["seed"])
            assert row["optimizer_step"]==row["updates"]=="20000"
            assert int(row["optimizer_elements"])<=int(row["parameter_count"])
            assert row["best_sha"]==expected["weights_sha"] and row["best_step"]==expected["best_step"]
            assert float(row["last_objective"])>=float(row["best_objective"])-1e-6
        first = read("train2500_curve",375)
        final = read("train20000_curve",3000)
        assert first==[x for x in final if int(x["step"])<=2500]
        print("All 375 interim curve records preserved in full runs.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--interim",action="store_true")
    main(cli.parse_args().interim)
