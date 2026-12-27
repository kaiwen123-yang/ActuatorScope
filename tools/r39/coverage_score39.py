"""Prediction replay under three missing-input conventions. No future sample or force in the readout."""
from base39 import *
from collections import defaultdict
from coverage39 import ROOT,FITS,files,obs,data,prior,first

PHASE=("total","common","hidden","before","first40","early","powered")
MEMORY=("zero","hold","decay")


def missing(values,valid,mode):
    assert len(values)==len(valid)
    i=np.arange(len(values))
    last=np.maximum.accumulate(np.where(valid,i,-1))
    if mode=="zero":
        return np.where(valid,values,0.)
    observed=np.where(last>=0,values[last.clip(min=0)],0.)
    if mode=="hold":
        return observed
    assert mode=="decay"
    return observed*np.exp(-.02*(i-last))


def predict(k,core,seal):
    flags=obs(k)["ok"]
    earlier=load(data.predfile(k,"grid50"))
    fields={("flag","diagnostic",0,"none",0):np.array(seal["priors"])[flags.astype(int)]}
    for name in ("zero","shift","effort","joint"):
        for seed in (SEEDS if name in ("effort","joint")else (0,)):
            y=earlier[f"{name}_{seed}"]
            for op in (MEMORY if name!="zero"else ("zero",)):
                fields[("old_"+name,"old",0,op,seed)]=missing(y,flags,op)
    for q,r,s in FITS:
        raw,level=core[q,r,s]
        for cut in (0,1):
            y=raw[k] if not cut else np.where(raw[k]>=level,raw[k],0.)
            for op in MEMORY:
                fields[(q,r,cut,op,s)]=missing(y,flags,op)
    return fields


def main():
    seal=read(ROOT/"frozen.json")
    core={}
    report=[]
    for q,r,s in FITS:
        f,w,p=files(q,r,s)
        info=read(p)
        assert sha(p)==seal["results"][f.stem] and info["sha"]==sha(f)
        core[q,r,s]=load(f),info["threshold"]
        report.append(dict(input=q,loss=r,seed=s,threshold_N=info["threshold"],weights=sha(w),steps=info["steps"]))
    export(ROOT/"threshold.csv",report)
    base={(r["method"],r["record"],int(r["seed"])):r for r in table(DOC/"cross_trials.csv")if r["mode"]=="grid50"}
    original={a["record"]:a for a in table(DOC/"contact_coverage.csv")}
    rows=[]
    meta={}
    old_error=[]
    for k in data.DEV:
        forecasts=predict(k,core,seal)
        observed=obs(k)["ok"]
        # Check causality of the hold/decay operation as well as the feature extractor.
        before=len(observed)//2
        late=observed.copy()
        late[before:]=~late[before:]
        x=np.linspace(0.,100.,len(late))
        for op in MEMORY:
            np.testing.assert_array_equal(missing(x,observed,op)[:before],missing(x,late,op)[:before])
        t0,y,valid,idx=first.sensor(k)
        fast=load(data.predfile(k,"fast"),"valid")["valid"]
        common=np.repeat(observed,10)[:len(t0)]&fast&valid
        assert common.sum()==int(original[k]["common_ticks"])
        offset=2*(np.arange(len(t0))-idx)
        delay=original[k]["first_zero_ms"]
        live=int(float(delay)) if delay else int(offset[-1]+1)
        starts=(offset>=0)&(offset<200)
        masks=dict(total=valid,common=common,hidden=valid&~common,
                   before=valid&(offset>=-200)&(offset<0),first40=valid&(offset>=0)&(offset<40),
                   early=valid&starts,powered=valid&starts&(offset<live))
        assert masks["powered"].sum()==int(original[k]["powered_ticks"])
        for (method,loss,cut,op,seed),series in forecasts.items():
            assert np.isfinite(series).all()
            pred=np.repeat(series.astype("d"),10)[:len(y)]
            e=pred-y
            scores={name:(float(np.linalg.norm(e[mask])/np.sqrt(mask.sum()))if mask.any()else "")
                    for name,mask in masks.items()}
            error=prior.alarms(series,10,valid,idx)
            if method.startswith("old_")and op=="zero":
                r=base[method.removeprefix("old_"),k,seed]
                old_error.extend([abs(float(r["whole_N"])-scores["total"]),abs(float(r["early_N"])-scores["early"])])
                assert error["false_before"]==int(r["pre"])and error["early_hit"]==int(r["detected"])
            rows.append(dict(input=method,loss=loss,cut=cut,memory=op,seed=seed,record=k,
                 **scores,**error,usable_alarm=int(error["early_hit"]and not error["false_before"]),
                 peak_error_N=abs(y[valid].max()-pred[valid].max()),mae_N=abs(e[valid]).mean()))
    assert max(old_error)<1.e-8
    keys=("input","loss","cut","memory")
    groups=defaultdict(list)
    for a in rows:
        groups[tuple(a[k]for k in keys)].append(a)
    summary=[]
    for config,values in groups.items():
        def group_mean(key):
            result=[]
            for rec in data.DEV:
                r=[a[key]for a in values if a["record"]==rec and a[key]!=""]
                if r:
                    result.append(np.mean(r))
            return np.mean(result)if result else ""
        summary.append(dict(**dict(zip(keys,config)),trials=len(values),records=len(data.DEV),
            **{k:group_mean(k)for k in (*PHASE,"peak_error_N","mae_N")},
            **{k:sum(a[k]for a in values)for k in ("false_before","early_hit","usable_alarm")},
            hit_delay_ms=group_mean("detection_ms"),worst_N=max(a["total"]for a in values)))
    export(ROOT/"coverage_summary.csv",summary)
    # Publish recording-level results with seed-level flags retained in the summary.
    detail=[]
    for config,values in groups.items():
        for k in data.DEV:
            z=[r for r in values if r["record"]==k]
            cols=dict(**dict(zip(keys,config)),record=k,versions=len(z))
            for key in (*PHASE,"peak_error_N","mae_N"):
                obs0=[a[key]for a in z if a[key]!=""]
                cols[key]=np.mean(obs0)if obs0 else ""
            for key in ("false_before","early_hit","usable_alarm"):
                cols[key]=sum(a[key]for a in z)
            detail.append(cols)
    export(ROOT/"coverage_trials.csv",detail)
    write(ROOT/"coverage_review.json",dict(checks=len(old_error),gap_N=max(old_error),rules=len(summary),
             record_rows=len(detail),rows=len(rows),lock=sha(ROOT/"frozen.json"),
             history=signed(__file__,first.__file__,prior.__file__)))
    print("checked",len(old_error),max(old_error),len(summary),len(rows))


if __name__=="__main__":
    main()
