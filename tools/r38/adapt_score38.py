"""Evaluate only fully locked adaptation trials. No closed-loop action choices in this report."""
from pathlib import Path
import csv,sys,itertools
import numpy as np
from scipy.stats import t
from core38 import SEEDS,sha,read,write,save,load
from adapt_data38 import B,CASES,advance,future,get
from adapt38 import MODES,options
from adapt_forecast38 import LOCK,signatures,real,HELD
from after38 import wait_stage
from closed38 import export,begin
from score38 import measures

S=B/"tables"
MAIN=("q_mrad","shaft_Nm","current_A","feedback_q_mrad","feedback_shaft_Nm","feedback_current_A")


def output(group,kind,seed,version):
    key=f"{group}_{kind}_{seed}"
    p=B/("ak" if group=="ak"else "forecast")/(key+".npz")
    f=p.with_suffix(".json")
    r=read(f)
    assert sha(f)==version["files"][key] and sha(p)==r["sha"] and r["source"]==version["signatures"]
    return load(p),r["batch_search_seconds"]


def rate(group,kind,seed,d,seconds):
    z=d["guard"]
    base=d["validation_before"].mean(1)
    fit=d["validation_after"].mean(1)
    select=d["accepted"].astype(bool)
    assert not np.any((d["fit"]==0)&select)
    assert np.array_equal(z,np.where(select,d["fit"],0))
    check=(fit<=.95*base)&(d["validation_after"]<=1.1*d["validation_before"]).all(1)
    np.testing.assert_array_equal(check,select)
    return dict(group=group,profile=kind,seed=seed,records=len(z),selected=int(select.sum()),
        changed_proposals=int((d["fit"]!=0).sum()),timing_only=int(((z>0)&(z<15)).sum()),
        fit_before=d["calibration_before"].mean(),fit_after=d["calibration_after"].mean(),
        validation_before=base.mean(),validation_candidate=fit.mean(),validation_guard=np.where(select,fit,base).mean(),
        search_batch_s=seconds)


def compare(tag,profile,m,k,p,q,family):
    d=q-p
    n=len(d)
    margin=-t.ppf(.025/family,n-1)*d.std(ddof=1)/np.sqrt(n)
    return dict(group=tag,profile=profile,reference=m,metric=k,parents=n,family=family,
            guard=p.mean(),other=q.mean(),gain=d.mean(),low=d.mean()-margin,high=d.mean()+margin,
            positive=int(d.mean()>margin),negative=int(d.mean() < -margin),
            improved=int((d>1.e-9).sum()),harmed=int((d< -1.e-9).sum()),
            tail=np.sort(d)[:int(np.ceil(.05*n))].mean())


def run():
    lock=read(LOCK)
    assert lock["signatures"]==signatures() and len(lock["files"])==18
    records,tracking,tests,choices=[],[],[],[]
    for wave in real.wave.WAVES:
        y=real.targets(wave)
        for seed in SEEDS:
            pred,seconds=output("ak",wave,seed,lock)
            choices.append(rate("ak",wave,seed,pred,seconds))
            for method in MODES:
                real.measure(records,wave,"belief",seed,method,pred[method+"_open"][:,0,:,:3],y)
    with (real.STORE/"latent_ak.csv").open() as f:
        first={(r["wave"],int(r["seed"]),int(r["repeat"])):r for r in csv.DictReader(f)
               if r["method"]=="belief" and r["mode"]=="frozen"}
    differences=[]
    for r in records:
        if r["mode"]=="nominal":
            old=first[r["wave"],r["seed"],r["repeat"]]
            differences.append([abs(r[k]-float(old[k]))for k in ("drive_mrad","current_A","speed_rad_s")])
    assert len(differences)==18
    for tag,kind in CASES:
        v=get(tag,kind)
        h=get(tag,kind,True)
        y=future(h,v)
        forecasts,seconds=output(tag,kind,0,lock)
        choices.append(rate(tag,kind,0,forecasts,seconds))
        trace=np.stack([advance(v,h,0,np.zeros((len(y),50)),begin(v,h),law)[0]for law in HELD],1)
        truth=dict(sequence=trace[...,:7],grid=trace[...,7:])
        ext=np.where(h["z"][:,16]<160,h["z"][:,23],0.)
        methods={}
        for m in MODES:
            p={k:forecasts[m+"_"+k]for k in ("open","sequence","expected")}
            p["external"]=forecasts["moment"]
            a=measures(p,y,truth,v["ref"].astype("d"),ext)
            assert all(np.isfinite(x).all() and len(x)==512 for x in a.values())
            methods[m]=a
            tracking.append(dict(group=tag,profile=kind,method=m,parents=512,
                **{k:(x.mean() if k!="external_sign" or tag in ("ad_mix","ad_moment") else "")
                   for k,x in a.items()}))
        for m in ("nominal","timing","fit"):
            for k in MAIN:
                tests.append(compare(tag,kind,m,k,methods["guard"][k],methods[m][k],216))
        print(tag,kind,len(tests),flush=True)
    assert tuple(map(len,(records,tracking,tests,choices)))==(90,60,216,18)
    result={}
    for label,data in (("ak",records),("prediction",tracking),("paired",tests),("acceptance",choices)):
        path=S/("adapt_"+label+".csv")
        export(path,data)
        result[path.name]=sha(path)
    write(S/"score.json",dict(version=sha(__file__),lock=sha(LOCK),files=result,
        maximum_previous_AK_gap=np.array(differences).max(0).tolist()))
    print("done",len(tests),len(records),np.array(differences).max(0))


if __name__=="__main__":
    if sys.argv[1:]==["after"]:
        wait_stage("adaptforecast")
    run()
