"""Rebuild trigger events and all scores from trajectory files and check the registered selection."""
import csv
import math
import numpy as np
from scipy.stats import t
from core38 import D,DOC,SEEDS,read,write,sha,load
from latent_risk_run38 import ROOT,FOLDER,OPTIONS,K,CAL,REVIEW,code,indices,cert
from latent_loop_report38 import baseline
from control_audit38 import recompute
from closed38 import COST_NAMES,EPS
from training_report38 import emit

METRICS=(*COST_NAMES,"eligible","violate","harm","trigger")
FAMILY=4*3*len(METRICS)


def numeric(bad,touch,level):
    # Calculate directly from the parent indicators, not from a pre-aggregated rate.
    exposed=bad.astype(float)-.20*touch.astype(float)
    values=[]
    for alt in (.01,.04,.08,.12,.16):
        bets=1.-(.20-alt)/.16*exposed
        assert bets.min()>0.
        values.append(math.fsum(map(math.log,bets)))
    largest=max(values)
    log_wealth=largest+math.log(sum(math.exp(x-largest)for x in values)/5.)
    lower=max(0.,touch.mean()-math.sqrt(-math.log(level)/(2*len(touch))))
    return log_wealth,lower,int(lower>.10 and log_wealth>=-math.log(level))


def verify(records,tag,lag,stamp):
    x,h,ref,dev=baseline(tag)
    n=len(x)
    delta=np.full((K,n,13),np.nan)
    changes=np.zeros((K,n),bool)
    selection=np.zeros((K,n,4))
    for seed in SEEDS:
        file=FOLDER/f"{tag}_{seed}_{lag}.npz"
        meta=read(file.with_suffix(".json"))
        assert sha(file)==meta["sha"] and stamp==meta["source"]
        data=load(file,"trace","decision")
        idx=indices(tag,seed)
        assert len(idx)==meta["histories"]
        for i,rule in enumerate(OPTIONS):
            path=data["trace"][i]
            np.testing.assert_array_equal(path[:,:lag],x[idx,:lag])
            cost=recompute(path,h[idx],ref[idx])
            values=cost-dev[idx]
            values[:,0]*=-1.
            changes[i,idx]=(abs(path[:,:,0]-x[idx,:,0])>EPS).any(1)
            delta[i,idx]=values
            selection[i,idx]=data["decision"][i,:,:,0]
    assert np.isfinite(delta).all()
    backup=load(FOLDER/f"sum_{tag}_{lag}.npz")
    np.testing.assert_array_equal(selection,backup["decisions"][:,:,:,0])
    diff=float(abs(delta-backup["total"]).max())
    assert diff<1.e-9
    np.testing.assert_array_equal(changes,backup["fork"]>=0)
    rows={}
    table=[]
    for i,rule in enumerate(OPTIONS):
        row=next(r for r in records if r["group"]==tag and int(r["lag"])==lag and r["rule"]==rule)
        active=changes[i].reshape(-1,2).any(-1)
        b=(backup["total"][i,:,1:]>EPS).any(-1)
        assert not (b&~changes[i]).any()
        bad=b.reshape(-1,2).any(-1)
        event=(delta[i,:,1:]>EPS).any(-1)
        np.testing.assert_array_equal(event,b)
        assert active.sum()==int(row["triggers"]) and bad.sum()==int(row["failures"])
        level=cert.CAL if tag in CAL else cert.CHECK
        loge,lower,ok=numeric(bad,active,level)
        if row["accepted"]!="":
            assert ok==int(row["accepted"])
        np.testing.assert_allclose([loge,lower],[float(row["log_e"]),float(row["lower"])],
                                   rtol=0.,atol=1.e-10)
        y=delta[i].reshape(-1,2,13).mean(1)
        summary=dict(zip(COST_NAMES,y.T))
        summary["eligible"]=np.where(b,0.,delta[i,:,0]).reshape(-1,2).mean(1)
        summary["violate"]=bad.astype("d")
        summary["harm"]=(delta[i,:,0]<-EPS).reshape(-1,2).any(1).astype("d")
        summary["trigger"]=active.astype("d")
        for key,k in zip(METRICS,("gain_mrad",*COST_NAMES[1:],"eligible_mrad",None,"harm","coverage")):
            if k is not None:
                assert abs(summary[key].mean()-float(row[k]))<1.e-10,k
        rows[rule]=summary
        table.append(dict(group=tag,lag=lag,rule=rule,parents=len(active),base_mrad=dev[:,0].mean(),
              actual_mrad=dev[:,0].mean()-y[:,0].mean(),changed_records=int(active.sum()),
              actual_effective=int((y[:,0]>.01).sum()),any_failure=int(bad.sum()),
              q_worst=float(y[:,0].min()),max_cost_difference=diff))
    return rows,table


def contrast(tag,lag,method,rows):
    ans=[]
    for alt in ("dev","mean","strict"):
        for name in METRICS:
            effect=rows[method][name]-(0. if alt=="dev" else rows[alt][name])
            if name not in ("track_mrad","eligible","trigger"):
                effect=-effect
            n=len(effect)
            radius=-t.ppf(.025/FAMILY,n-1)*effect.std(ddof=1)/np.sqrt(n)
            val=effect.mean()
            ans.append(dict(group=tag,lag=lag,rule=method,other=alt,metric=name,family=FAMILY,
                n=n,benefit=val,low=val-radius,high=val+radius,positive=int(val>radius),negative=int(val < -radius)))
    return ans


def main():
    source=code()
    selected=read(ROOT/"selected.json")
    assert selected["table"]==sha(ROOT/"risk_cal.csv") and selected["code"]==source
    assert read(ROOT/"matrix_pilot.json")["version"]==source
    checks,pairs=[],[]
    files={}
    for split,tags in (("cal",CAL),("review",REVIEW)):
        p=ROOT/("risk_"+split+".csv")
        state=read(ROOT/(split+"_done.json"))
        assert sha(p)==state["sha"] and state["signature"]==source
        assert state["selection"]==sha(ROOT/"selected.json") and state["picked"]==selected["picked"]
        files[p.name]=sha(p)
        with p.open() as f:
            records=list(csv.DictReader(f))
        assert len(records)==76
        for lag in (4,1):
            prior=selected["picked"][str(lag)]
            if split=="cal":
                groups=[[r for r in records if r["rule"]==m and int(r["lag"])==lag] for m in OPTIONS]
                winners=[(min(float(r["eligible_mrad"])for r in group),-j)for j,group in enumerate(groups)
                            if all(int(r["accepted"])for r in group)]
                assert prior==(OPTIONS[-max(winners)[1]] if winners else None)
            for tag in tags:
                data,table=verify(records,tag,lag,source)
                checks.extend(table)
                if split=="review" and prior:
                    assert all(int(r["selected"])==int(r["rule"]==prior) for r in records
                              if int(r["lag"])==lag and r["group"]==tag)
                    pairs.extend(contrast(tag,lag,prior,data))
        emit("policy_"+split,records)
    assert len(checks)==152
    emit("policy_audit",checks)
    if pairs:
        emit("policy_paired",pairs)
    write(DOC/"policy_check.json",dict(source=sha(__file__),version=source,
           files=files,policies=len(OPTIONS),rows=len(checks),pairs=len(pairs),parents=4096,
           histories=len(checks)*2048,picked=selected["picked"],check=read(ROOT/"matrix_pilot.json")["checks"],
           peak_difference=max(r["max_cost_difference"] for r in checks)))
    write(DOC/"policy_fits.json",read(ROOT/"fitted.json"))
    print("verified",len(checks),len(pairs),max(r["max_cost_difference"] for r in checks))


if __name__=="__main__":
    main()
