"""Second calculation of locked P1/P2 tables and the two distinct intervention errors."""
from collections import defaultdict
import csv
import numpy as np
from scipy.stats import t
from core38 import D, DOC, P1, SPEC, read, checked, sha, raw, load, write
from training_report38 import emit

S=D/"results"
P=D/"pred"


def rows(name):
    with (S/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def error(x):
    return np.linalg.norm(x,axis=-1)/np.sqrt(x.shape[-1])


def collapse(x):
    return x.reshape(-1,2).mean(1)


def scalar(x):
    return error(x.reshape(len(x),-1))


def contrast(x):
    effect=x[:,1:]-x[:,0,None]
    return np.diff(effect.reshape((-1,2,*effect.shape[1:])),axis=1)[:,0]


def recompute(f,y,h,ref):
    a=load(f)
    result={}
    for idx,unit,name in [(3,1000.,"q_mrad"),(4,1.,"shaft_Nm")]:
        diff=unit*(a["open"][...,idx].astype("d")-h["truth"][...,idx].astype("d"))
        result[name]=collapse(scalar(diff))
        result["interaction_"+name]=scalar(contrast(diff))
        result["zero_"+name]=scalar(contrast(unit*h["truth"][...,idx].astype("d")))
        result["feedback_"+name]=collapse(error(unit*(a["sequence"][...,idx+1]-y[...,idx+1])).mean(1))
    loss=error(y[...,4]-ref[:,None])*1000.
    result["cost_mrad"]=collapse(abs(a["expected"][...,0]-loss).mean(1))
    return result,a.get("external")


def check():
    lock=P/"locked.json"
    signatures=read(lock)
    assert signatures["files"]==272
    scores=rows("prediction_primary")
    zero=rows("prediction_zero")
    seeds=rows("prediction_seeds")
    extra=rows("prediction_more")
    summary=rows("prediction")
    assert list(map(len,[scores,zero,seeds,extra,summary]))==[280,6,272,648,96]
    cache={}
    for r in seeds:
        key=(r["group"],r["method"],int(r["seed"]))
        assert key not in cache
        cache[key]=r
    comparisons=[]
    offsets=[]
    largest=0.
    for tag in P1:
        h=checked(tag,"teacher",("truth","z"))
        ref=checked(tag,"visible",("ref",))["ref"].astype("d")
        p=S/f"actual_{tag}.npz"
        stamp=read(p.with_suffix(".json"))
        assert stamp["lock"]==sha(lock) and stamp["sha"]==sha(p) and stamp["target"]==sha(raw(tag,"teacher"))
        y=load(p,"sequence")["sequence"]
        goals=defaultdict(list)
        moment=defaultdict(list)
        for key,val in signatures["predictors"].items():
            method,seed=key.rsplit("_",1)
            f=P/f"{key}_{tag}.npz"
            metapath=P/(key+".json")
            assert sha(metapath)==val and sha(f)==read(metapath)["files"][tag]
            r,ext=recompute(f,y,h,ref)
            original=cache[tag,method,int(seed)]
            for name in r:
                assert len(r[name])==SPEC[tag][1]
                if name in original:
                    largest=max(largest,abs(r[name].mean()-float(original[name])))
            goals[method].append(r)
            if ext is not None:
                moment[method].append(ext.astype("d"))
        assert largest<3.e-10
        avg={m:{k:np.mean([q[k] for q in data],axis=0) for k in data[0]} for m,data in goals.items()}
        for a in scores+zero:
            if a["group"]!=tag:
                continue
            key=a["metric"]
            b=a["reference"]
            x=avg["joint"][key]
            other=avg[b][key] if b!="zero" else avg["joint"][key.replace("interaction","zero")]
            delta=other-x
            q=np.sqrt((np.square(delta-delta.mean()).sum())/(len(delta)*(len(delta)-1)))
            crit=-t.ppf(.025/int(a["family"]),len(delta)-1)
            truth=[x.mean(),other.mean(),delta.mean(),delta.mean()-q*crit,delta.mean()+q*crit]
            got=[float(a[k])for k in ("joint","other","gain","low","high")]
            np.testing.assert_allclose(got,truth,atol=1.e-9,rtol=0.)
            assert int(a["positive"])==(truth[3]>0) and int(a["negative"])==(truth[4]<0)
            comparisons.append((b,key,tag))
        if tag in ("external","external_mix"):
            n=SPEC[tag][1]
            active=h["z"][1::2,23]
            age=SPEC[tag][2]-h["z"][1::2,16]
            assert np.all(abs(active)>=.04) and np.all(h["z"][::2,23]==0) and min(age)>=1
            bins={"all":np.ones(n,bool),"1-2":age<=2,"3-10":(age>=3)&(age<=10),"11-64":age>=11}
            assert np.all(sum(v.astype(int) for k,v in bins.items() if k!="all")==1)
            for method,v in moment.items():
                a=np.stack(v)
                assert a.shape==(3,n*2)
                for label,mask in bins.items():
                    true=active[mask]
                    estimate=a[:,1::2][:,mask]
                    absent=a[:,::2][:,mask]
                    offsets.append(dict(group=tag,model=method,seen=label,parents=int(mask.sum()),
                        zero_changed_Nm=abs(true).mean(),changed_MAE_Nm=abs(estimate-true).mean(),
                        unchanged_MAE_Nm=abs(absent).mean(),changed_sign=(np.sign(estimate)==np.sign(true)).mean(),
                        mean_predicted_abs_Nm=abs(estimate).mean(),
                        changed_better_zero=(abs(estimate-true)<abs(true)).mean()))
        print(tag,"checked",len(comparisons),flush=True)
    assert len(set(comparisons))==286
    emit("external_age",offsets)
    for name,table in (("prediction",summary),("prediction_primary",scores),("prediction_zero",zero),
                       ("prediction_seeds",seeds),("prediction_more",extra)):
        emit(name,table)
    write(DOC/"prediction_audit.json",dict(source=sha(__file__),files=signatures["files"],
          locked=sha(lock),max_seed_difference=largest,checked_contrasts=len(comparisons),
          parents=sum(SPEC[k][1] for k in P1),external_cells=len(offsets)))
    print("largest",largest)


if __name__=="__main__":
    check()
