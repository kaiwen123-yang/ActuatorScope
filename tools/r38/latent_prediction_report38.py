"""Independent tensor reductions for the 502 registered latent-observer comparisons."""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t
from core38 import DOC,D,SPEC,sha,read,load,write,checked
from latent_data38 import N,FORECAST
from forecast_audit38 import recompute
from training_report38 import emit

ROOT=N/"pred"
S=N/"results"


def run():
    names=("prediction","primary","seeds","more","zero","force","age","reliability")
    data={}
    for n in names:
        with (S/f"latent_{n}.csv").open() as f:
            data[n]=list(csv.DictReader(f))
    records=data["primary"]+data["zero"]+data["force"]
    assert len(records)==502 and len(set((r["group"],r["reference"],r["metric"])for r in records))==502
    p=ROOT/"locked.json"
    locked=read(p)
    cache={(v["group"],v["method"],int(v["seed"])):v for v in data["seeds"]}
    assert len(cache)==locked["files"]==536
    worst=0.
    count=0
    proof=[]
    for tag in FORECAST:
        h=checked(tag,"teacher",("z","truth"))
        ref=checked(tag,"visible",("ref",))["ref"].astype("d")
        reference=S/f"{tag}.npz"
        meta=read(reference.with_suffix(".json"))
        assert sha(reference)==meta["sha"] and meta["lock"]==sha(p)
        y=load(reference,"sequence")["sequence"]
        ext=np.where(h["z"][:,16]<SPEC[tag][2],h["z"][:,23],0.)
        values=defaultdict(list)
        for key,enc in locked["predictors"].items():
            method,seed=key.rsplit("_",1)
            q=ROOT/(key+".json")
            f=ROOT/f"{key}_{tag}.npz"
            assert sha(q)==enc and read(q)["files"][tag]==[sha(f),meta["inputs"],sha(D/"physics"/(tag+".npz"))]
            r,pred=recompute(f,y,h,ref)
            for metric,number in r.items():
                if metric.startswith("zero_"):
                    continue
                old=float(cache[tag,method,int(seed)][metric])
                worst=max(worst,abs(number.mean()-old))
            if pred is not None:
                r["external_changed_Nm"]=abs(pred[1::2]-ext[1::2])
                r["external_base_Nm"]=abs(pred[::2]-ext[::2])
                r["incorrect_sign"]=(pred[1::2]*ext[1::2]<=0).astype("d")
            values[method].append(r)
        for r in records:
            if r["group"]!=tag:
                continue
            other,key=r["reference"],r["metric"]
            avg=lambda m,k:np.mean([q[k]for q in values[m]],axis=0)
            refvalue=avg(other,key) if other!="zero" else avg("belief",key.replace("interaction","zero"))
            primary=avg("belief",key)
            d=refvalue-primary
            n=len(d)
            multiplier=-t.ppf(.025/int(r["family"]),n-1)
            margin=multiplier*np.linalg.norm(d-d.mean())/np.sqrt(n*(n-1))
            np.testing.assert_allclose([primary.mean(),refvalue.mean(),d.mean(),d.mean()-margin,d.mean()+margin],
                    [float(r[k])for k in ("belief","other","gain","low","high")],rtol=0.,atol=1.e-9)
            assert int(r["positive"])==(d.mean()>margin) and int(r["negative"])==(d.mean() < -margin)
            count+=1
        print("verified",tag,count,worst,flush=True)
    assert worst<1.e-10 and count==502
    # Expected calibration errors are descriptive. Correlated seeds and windows do not increase n.
    bins=defaultdict(list)
    for r in data["reliability"]:
        bins[r["group"],r["model"],r["kind"],r["bin"]].append(r)
    cells=defaultdict(list)
    for (tag,m,k,b),records in bins.items():
        n=sum(int(r["n"])for r in records)
        mu=lambda col:sum(float(r[col])*int(r["n"])for r in records)/n
        cells[tag,m,k].append((n,mu("predicted"),mu("actual")))
    for (tag,m,k),cells0 in cells.items():
        n=sum(s[0]for s in cells0)
        assert n==6144
        proof.append(dict(group=tag,model=m,target=k,independent_parents=1024,trajectories=n,
            ece_10=sum(n0*abs(p0-p1)for n0,p0,p1 in cells0)/n,
            predicted_rate=sum(n0*p0 for n0,p0,p1 in cells0)/n,
            empirical_rate=sum(n0*p1 for n0,p0,p1 in cells0)/n))
    emit("latent_calibration",proof)
    for name,rows in data.items():
        emit("latent_"+name,rows)
    write(DOC/"latent_prediction_check.json",dict(lock=sha(p),source=sha(__file__),
        files={k:sha(S/f"latent_{k}.csv") for k in names},checked=502,seeds=536,largest_difference=worst))


if __name__=="__main__":
    run()
