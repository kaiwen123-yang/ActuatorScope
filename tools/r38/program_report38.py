"""Audit training, signed trajectory contrasts, U prediction tables and AK repeats from source arrays."""
from collections import defaultdict
import csv
import sys
import numpy as np
from scipy.stats import t
from core38 import D,SRC,DOC,SEEDS,read,load,sha,write,signed
from program_data38 import U,S,KINDS,TEST,INITIAL,TRAIN,SPEC,data
import program_predict38 as pred
import program_score38 as assess
import program_train38 as train
from forecast_audit38 import collapse,scalar,contrast,error
from closed38 import export
from after38 import wait_stage,run


def training():
    models=[]
    curves=[]
    for m in pred.model.METHODS:
        for seed in SEEDS:
            key=f"{m}_{seed}"
            path=U/"models"/(key+".pt")
            receipt=path.with_suffix(".json")
            r=read(receipt)
            assert r["fields"]==list(train.FIELDS)
            assert r["recipe"]==dict(method=m,seed=seed,batch=512,steps=256,epochs=32,
                                       version=train.source(),split=sha(S/"split.json"))
            assert len(r["curve"])==32 and r["steps"]==8192
            assert pred.checkpoint(m,seed)==r["weights"] and sha(path.with_suffix(".resume"))==r["checkpoint"]
            assert r["parameters"]==(1255043 if m=="neural"else 1127837)
            last=0.
            for t0,item in enumerate(r["curve"],1):
                assert t0==item["epoch"] and item["elapsed"]>last
                last=item["elapsed"]
                row=dict(model=m,seed=seed,epoch=t0,cumulative_s=last)
                for k in ("train","valid"):
                    assert np.isfinite(item[k]).all()
                    keys=r["fields"]+(["gradient"]if k=="train"else [])
                    row.update(zip([k+"_"+name for name in keys],item[k],strict=True))
                assert row["train_gradient"]>0.
                curves.append(row)
            models.append(dict(model=m,seed=seed,parents=sum(SPEC[tag][1]for tag in TRAIN),
                histories=131072,steps=r["steps"],parameters=r["parameters"],peak_mib=r["peak_mib"],
                seconds=last,weights=r["weights"],resume=r["checkpoint"],record=sha(receipt)))
    assert len(curves)==576 and len({a["weights"]for a in models})==18
    assert sum(a["steps"]for a in models)==147456
    export(S/"program_curves.csv",curves)
    export(S/"program_models.csv",models)
    write(S/"fit_report.json",dict(models=sha(S/"program_models.csv"),curves=sha(S/"program_curves.csv"),
                registered=sha(DOC/"program_training.json"),source=sha(__file__)))
    print("verified fits",len(models),len(curves),flush=True)


def table(name):
    with (S/(name+".csv")).open()as f:
        return list(csv.DictReader(f))


def series(key,group):
    result={}
    for row in table(key):
        code=tuple(row[n]for n in group.split())
        assert code not in result
        result[code]=row
    return result


def contrast_program(y,x):
    u=y[:,1:]-y[:,:1]
    v=x[:,1:]-x[:,:1]
    return u-v


def energy(tag,kind,m,s,label,name,truth,fitted):
    cross=np.mean(truth*fitted,dtype="d")
    a,b=np.mean(truth**2,dtype="d"),np.mean(fitted**2,dtype="d")
    c=np.mean((truth-fitted)**2,dtype="d")
    np.testing.assert_allclose(c,a+b-2.*cross,atol=1.e-11,rtol=1.e-11)
    return dict(group=tag,profile=kind,method=m,seed=s,contrast=label,metric=name,parents=512,
        true_mean_square=a,estimated_mean_square=b,cross=cross,residual_mean_square=c,delta_mean_square=a-c,
        cosine=cross/np.sqrt(a*b)if a*b>1.e-28 else "",relative_improvement=1.-c/a if a>1.e-14 else "")


def calculate(tag,j,m,s,guess,gold,ref,z,power):
    kind=KINDS[j]
    f,y=guess["open"][j].astype("d"),gold["truth"][j].astype("d")
    trace=gold["sequence"][j]
    trajectory=guess["sequence"][j].astype("d")
    result={}
    for i,scale,key in ((3,1000.,"q_mrad"),(4,1.,"shaft_Nm")):
        target=y[...,i]*scale
        fitted=f[...,i]*scale
        result[key]=collapse(scalar(fitted-target))
        expected,actual=contrast(fitted),contrast(target)
        result["interaction_"+key]=scalar(expected-actual)
        result["zero_"+key]=scalar(actual)
        result["feedback_"+key]=collapse(error((trajectory[...,i+1]-trace[...,i+1])*scale).mean(1))
        power.append(energy(tag,kind,m,s,"mechanical",key,actual,expected))
        if j:
            expected=contrast_program(fitted,guess["open"][0,...,i].astype("d")*scale)
            actual=contrast_program(target,gold["truth"][0,...,i].astype("d")*scale)
            result["factor_"+key]=collapse(scalar(expected-actual))
            result["zero_factor_"+key]=collapse(scalar(actual))
            result["amplitude_factor_"+key]=collapse(scalar(expected))
            power.append(energy(tag,kind,m,s,"program",key,actual,expected))
    cost=1000.*error(trace[...,4]-ref[:,None])
    result["cost_mrad"]=collapse(abs(guess["expected"][j,...,0]-cost).mean(1))
    target=z[:,23]*(z[:,16]<=SPEC[tag][2]-1)
    ext=guess["external"][j].astype("d")
    result["external_changed_Nm"]=abs(ext-target)[1::2]
    result["external_base_Nm"]=abs(ext-target)[::2]
    result["incorrect_sign"]=(np.sign(ext)!=np.sign(target))[1::2].astype(float)
    return result


def test_row(row,v,w):
    a=np.stack(v)
    b=np.stack(w)
    z=(b-a).mean(0)
    n=len(z)
    assert n==int(row["parents"])==512
    q=-t.ppf(.025/int(row["family"]),n-1)
    width=q*np.linalg.norm(z-z.mean())/np.sqrt(n*(n-1))
    fields=("drive","other","gain","low","high","worst_5pct","seed1","seed2","seed3")
    x=np.asarray([a.mean(),b.mean(),z.mean(),z.mean()-width,z.mean()+width,
                  np.sort(z)[:26].mean(),*(b-a).mean(1)])
    y=np.asarray([float(row[k])for k in fields])
    assert int(row["positive"])==int(x[3]>0) and int(row["negative"])==int(x[4]<0)
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=1.e-11)
    return abs(x-y).max()


def recheck():
    receipt=read(S/"scores.json")
    assert receipt["lock"]==sha(pred.LOCK)and receipt["source"]==sha(assess.__file__)
    for name,digest in receipt["tables"].items():
        assert sha(S/name)==digest
    files=read(pred.LOCK)["files"]
    seeds=series("program_seeds","group profile method seed")
    means=series("program_prediction","group profile method")
    power=[]
    checks=[]
    seen=set()
    names=assess.TABLES[1:7]
    for tab,family in zip(names,(1120,448,448,240,120,24),strict=True):
        terms=table(tab)
        assert len(terms)==family
        for d in terms:
            key=(d["group"],d["reference"],d["metric"])
            assert int(d["family"])==family and key not in seen
            seen.add(key)
            checks.append(d)
    largest=0.
    count=0
    for tag in TEST:
        u=data(tag)
        h=data(tag,True)
        q=S/f"actual_{tag}.npz"
        info=read(q.with_suffix(".json"))
        assert info["sha"]==sha(q) and info["lock"]==sha(pred.LOCK)
        gold=load(q)
        cache=defaultdict(list)
        for m,s in pred.JOBS:
            token=f"{m}_{s}"
            stamp=pred.PRE/(token+".json")
            f=pred.path(m,s,tag)
            assert files[token]==sha(stamp) and read(stamp)["records"][tag][0]==sha(f)
            guess=load(f)
            for j,kind in enumerate(KINDS):
                a=calculate(tag,j,m,s,guess,gold,u["ref"][j].astype("d"),h["z"][j],power)
                for key in assess.KEYS:
                    got=float(seeds[tag,kind,m,str(s)][key])
                    largest=max(largest,abs(a[key].mean()-got))
                cache[kind,m].append(a)
        for kind in KINDS:
            for m in pred.METHODS:
                row=means[tag,kind,m]
                for k in cache[kind,m][0]:
                    if k in row and row[k]:
                        largest=max(largest,abs(np.mean([x[k]for x in cache[kind,m]])-float(row[k])))
            for d in checks:
                if d["group"]!=tag+"_"+kind:
                    continue
                m,k=d["reference"],d["metric"]
                left=[q[k]for q in cache[kind,"drive"]]
                right=([q[k.replace("interaction_","zero_")]for q in cache[kind,"drive"]]
                      if m=="zero"else [q[k]for q in cache[kind,m]])
                largest=max(largest,test_row(d,left,right))
                count+=1
        print("audited",tag,count,largest,flush=True)
    assert count==len(checks)==2400 and len(power)==3360 and largest<1.e-9
    export(S/"program_energy.csv",power)
    result=recorded()
    write(S/"program_audit.json",dict(source=sha(__file__),seeds=len(seeds),groups=len(means),
       signature=sha(pred.LOCK),tables=receipt["tables"],families=names,comparisons=count,
       max_gap=largest,energy_rows=len(power),energy=sha(S/"program_energy.csv"),records=result))
    print("audited",len(seeds),len(means),count,len(power),result,flush=True)


def recorded():
    f=series("program_ak","wave method seed mode repeat")
    base=read(S/"recorded.json")
    assert base["source"]==sha(pred.LOCK)
    tot=0
    largest=0.
    for wave in pred.real.wave.WAVES:
        p=assess.calibrated_path(wave)
        assert base["calibrated"][wave]==sha(p)
        fit=load(p)
        y=pred.real.targets(wave)
        tot+=len(y)
        for m,s in pred.JOBS:
            name=m+"_"+str(s)
            path=pred.akfile(m,s,wave)
            assert sha(path)==read(pred.PRE/(name+".json"))["records"][wave][0]
            for mode,x in (("frozen",load(path)["sensor"]),("live",fit[name])):
                for n,(a,b)in enumerate(zip(np.split(x,3),np.split(y,3),strict=True),1):
                    r=f[wave,m,str(s),mode,str(n)]
                    assert int(r["n"])==len(a)
                    rmse=np.linalg.norm((a-b).reshape(-1,3),axis=0)/np.sqrt(10.*len(a))
                    goal=np.array([rmse[0]*1.e3,rmse[1],rmse[2],
                          1.e3*np.linalg.norm(a[:,-1,0]-b[:,-1,0])/np.sqrt(len(a)),
                          abs(abs(a[...,2]).max(1)-abs(b[...,2]).max(1)).mean()])
                    value=np.array([float(r[k])for k in ("drive_mrad","speed_rad_s","current_A","last_mrad","peak_error_A")])
                    largest=max(largest,abs(goal-value).max())
    assert tot==1164 and len(f)==360 and largest<1.e-9
    return dict(windows=tot,rows=len(f),runs=6,worst=largest,table=sha(S/"program_ak.csv"))


if __name__=="__main__":
    if sys.argv[1]=="fits":
        training()
    elif sys.argv[1]=="check":
        recheck()
    elif sys.argv[1]=="after":
        wait_stage(sys.argv[2])
        run("queue38.py","verify","program_training")
        training()
        wait_stage(sys.argv[3])
        run("queue38.py","verify","program_forecast")
        recheck()
    else:
        raise ValueError(sys.argv[1])
