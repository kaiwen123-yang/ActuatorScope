"""Recompute matched-fit timing and structure contrasts from all 360 frozen tensor sets."""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t
from core38 import D,DOC,read,load,sha,write,checked
from horizon_data38 import T,N,FRESH,STUDY,STAGES,SEEDS
from horizon_train38 import stem,source
from forecast_audit38 import recompute
from training_report38 import emit

S=T/"results"


def training():
    models=[]
    curves=[]
    for method in STUDY:
        for seed in SEEDS:
            seen=set()
            for stage in STAGES:
                path=stem(method,stage,seed)
                meta=read(path.with_suffix(".json"))
                r=meta["recipe"]
                assert r["source"]==source() and r["initial"]==sha(N/"models"/f"{method}_{seed}.pt")
                assert r["horizon"]==(10 if stage=="short"else 50)
                assert meta["sha"]==sha(path) and meta["resume"]==sha(path.with_suffix(".resume"))
                assert meta["steps"]==4096 and len(meta["curve"])==16
                seen.add(r["initial"])
                models.append(dict(model=method,phase=stage,seed=seed,labels=r["horizon"],initial=r["initial"],
                        final=meta["sha"],resume=meta["resume"],steps=meta["steps"],
                        seconds=meta["curve"][-1]["seconds"],peak_mib=meta["peak_mib"]))
                for j,b in enumerate(meta["curve"],1):
                    assert j==b["epoch"]
                    row=dict(model=method,seed=seed,phase=stage,epoch=j,elapsed_s=b["seconds"])
                    for k in ("train","valid"):
                        cols=meta["fields"]+(["gradient"] if k=="train"else [])
                        assert np.isfinite(b[k]).all()
                        row.update(zip([k+"_"+q for q in cols],b[k],strict=True))
                    curves.append(row)
            assert len(seen)==1
    assert sum(r["steps"]for r in models)==98304 and len(curves)==384
    emit("duration_curves",curves)
    emit("duration_models",models)


def table(name):
    with (S/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def run():
    training()
    seal=T/"pred/lock.json"
    files=read(seal)["records"]
    seeds=table("duration_seeds")
    seed={(x["group"],x["model"],x["version"],int(x["seed"])):x for x in seeds}
    assert len(seed)==360 and len(files)==45
    tables={k:table("duration"+k)for k in ("","_time","_structure","_extra","_seeds")}
    worst=0.
    count=0
    for tag in FRESH:
        target=checked(tag,"teacher",("truth",))
        ref=checked(tag,"visible",("ref",))["ref"].astype("d")
        path=S/(tag+".npz")
        assert read(path.with_suffix(".json"))["version"]==sha(seal)
        assert read(path.with_suffix(".json"))["sha"]==sha(path)
        actual=load(path,"sequence")["sequence"]
        pred=defaultdict(list)
        for tokens,hash0 in files.items():
            m,phase,s=tokens.split("_")
            p=T/"pred"/(tokens+".json")
            assert hash0==sha(p)
            f=T/"pred"/f"{tokens}_{tag}.npz"
            assert sha(f)==read(p)["files"][tag][0]
            q,_=recompute(f,actual,target,ref)
            original=seed[tag,m,phase,int(s)]
            for name,value in q.items():
                if name in original:
                    worst=max(worst,abs(float(original[name])-value.mean()))
            pred[m,phase].append(q)
        avg=lambda name,phase,key:np.mean([x[key]for x in pred[name,phase]],0)
        for stem0 in ("_time","_structure","_extra"):
            for row in tables[stem0]:
                if row["group"]!=tag:
                    continue
                method=row.get("model","belief")
                stage=row.get("phase","long")
                key=row["metric"]
                old=row["reference"]
                a=avg(method,stage,key)
                if old in ("short","initial"):
                    b=avg(method,old,key)
                elif old=="zero":
                    b=avg(method,stage,key.replace("interaction","zero"))
                else:
                    b=avg(old,stage,key)
                d=b-a
                n=len(d)
                radius=-t.ppf(.025/int(row["family"]),n-1)*np.linalg.norm(d-d.mean())/np.sqrt(n*(n-1))
                np.testing.assert_allclose([a.mean(),b.mean(),d.mean(),d.mean()-radius,d.mean()+radius],
                    [float(row[k])for k in ("candidate","other","gain","low","high")],atol=1.e-9,rtol=0.)
                assert int(row["positive"])==(d.mean()>radius) and int(row["negative"])==(d.mean() < -radius)
                count+=1
        print(tag,count,worst,flush=True)
    assert worst<1.e-9 and count==854
    for suffix,rows in tables.items():
        emit("duration"+suffix,rows)
    write(DOC/"duration_check.json",dict(version=sha(__file__),seal=sha(seal),checks=count,
        seed_rows=len(seed),max_seed_gap=worst,parents=4096,training_steps=98304))


if __name__=="__main__":
    run()
