"""Public summary integrity and rule correspondence for the program/latency stress."""
from pathlib import Path
import csv
import numpy as np
from core38 import D,DOC,read,sha,write,load
from firmware38 import X,ALL
from latent_cpu38 import CTRL
from latent_online38 import CASES,COUNT
from latent_certificate38 import certificate
from training_report38 import emit

S=X/"tables"


def fetch(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def audit():
    policy=read(S/"firmware_policy.json")
    run=read(CTRL/"run.json")
    assert policy["version"]["selected"]==run["version"]["rules"]
    assert policy["version"]["forecasts"]==run["version"]["forecast"]
    tables={}
    for path,keys in [(S,policy["output"]),(CTRL,run["summaries"])]:
        for k,h in keys.items():
            key=k.removesuffix(".csv")
            p=path/(key+".csv")
            assert sha(p)==h
            tables[key]=fetch(p)
            emit(key,tables[key])
    rows=tables["firmware_policy"]
    assert len(rows)==108
    for r in rows:
        assert int(r["parents"])==512 and int(r["untriggered_bad"])==0
        if r["primary"]=="1":
            assert r["rule"]==run["version"]["rules"][r["lag"]]
            check=certificate(512,int(r["triggers"]),int(r["failures"]),.05/72.)
            assert int(r["accepted"])==check["accepted"]
    records=[]
    for lag in (1,4):
        all_times=[]
        all_ticks=[]
        missed=[]
        for tag,kind in CASES:
            name=CTRL/f"{tag}_{kind}_{lag}.npz"
            note=read(name.with_suffix(".json"))
            assert note["sha"]==sha(name) and note["version"]==run["version"]
            x=load(name)
            times=x["times"][:,1]
            assert times.shape==(128,4,8)
            assert np.all((times[...,5:8].sum(-1)==1))
            skipped=times[...,5]>0.
            solved=~skipped
            span=times[...,1:4].sum(-1)
            np.testing.assert_array_equal(solved&(span>20*lag),times[...,6]>0.)
            assert np.all(times[...,4][skipped]==-1)
            # A missed update must leave the preceding commitment unchanged, down to its last tick.
            plans=x["plans"][:,1]
            before=np.concatenate([np.zeros_like(plans[:,:1]),plans[:,:-1]],1)
            inactive=times[...,7]==0
            np.testing.assert_array_equal(plans[inactive],before[inactive])
            all_times.extend(span[solved])
            all_ticks.extend(x["updates"][:,1].ravel())
            missed.append([len(span.ravel()),skipped.sum(),times[:,:,6].sum(),times[:,:,7].sum()])
        count,skips,late,on_time=np.sum(missed,axis=0).astype(int)
        assert count==2048 and count==skips+late+on_time
        med,p95,p99,big=np.percentile(all_times,[50,95,99,100])
        records.append(dict(lag=lag,requests=count,skipped=skips,solved=count-skips,late=late,
           delivered=on_time,p50_ms=med,p95_ms=p95,p99_ms=p99,max_ms=big,updates=len(all_ticks),
           observe_p95=np.percentile(all_ticks,95),observe_max=max(all_ticks)))
    emit("online_pooled",records)
    write(DOC/"online_check.json",dict(source=sha(__file__),cpu=run,policy=policy,
        timing_comparisons=run["requested"],hypotheses=policy["tests"]))
    print(records)
    print("verified",policy["executions"],run["executions"])


if __name__=="__main__":
    audit()
