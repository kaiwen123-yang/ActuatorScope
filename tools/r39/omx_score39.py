"""Score locked fold predictions only. Six original validation records stay separate."""
from base39 import *
from collections import defaultdict
import omx39 as o

METRICS=("rms_N","mean_N","amplitude_rms_N","dot_cos","contact_points","peak_abs_N",
         "next_hold_N","six_hold_N","gt_rms_N","free_pred_rms_N","free_fraction_over1")


def score(truth,guess,free):
    y=truth[:,0]
    r=lambda v:np.linalg.norm(v)/np.sqrt(len(v))
    amp=np.linalg.norm(y,axis=1)
    yhat=np.linalg.norm(guess,axis=1)
    select=amp>1.
    b=np.maximum(yhat*amp,1.e-9)
    cos=(y*guess).sum(1)/b
    err=np.linalg.norm(y-guess,axis=1)
    np.testing.assert_allclose(np.sqrt((err@err)/len(y)),r(y-guess),rtol=1.e-11)
    return dict(rms_N=r(y-guess),mean_N=err.mean(),amplitude_rms_N=r(yhat-amp),
        dot_cos=float(cos[select].mean())if select.any()else "",contact_points=int(select.sum()),
        peak_abs_N=abs(yhat.max()-amp.max()),next_hold_N=r(truth[:,1]-guess),six_hold_N=r(truth[:,2]-guess),
        gt_rms_N=r(y),free_pred_rms_N=r(free)if free is not None else "",
        free_fraction_over1=float((np.linalg.norm(free,axis=1)>1.).mean())if free is not None else "")


def report():
    locked=read(o.R/"locked.json")
    lookup={(r["panel"],r["axis"],int(r["record"]),r["condition"]):float(r["rmse_N"])
            for r in table(CODE/"experiments/r38/force_offset.csv")}
    checks=[]
    rows=[]
    for w,which in zip(o.TRIALS,["train","validation"],strict=True):
        data=o.part(which)
        y=o.target(which)
        for axis,m,seed in o.tasks():
            f,meta,*_=o.files(axis,m,seed)
            assert sha(meta)==locked[f.stem] and sha(f)==read(meta)["pred"]
            stored=load(f)
            prefix=w+"_contact_"
            mask=data["axis"]==axis
            rec=data["id"][mask]
            labels=y[mask]
            direction=data["direction"][mask]
            for k,x in stored.items():
                if not k.startswith(prefix):
                    continue
                method=k[len(prefix):]
                ref=stored.get(w+"_reference_"+method)
                assert (ref is None)==(method=="matched")
                for j in np.unique(rec):
                    loc=rec==j
                    result=score(labels[loc],x[loc],ref[loc]if ref is not None else None)
                    if method in ("raw","free_mean","matched"):
                        checks.append(abs(result["rms_N"]-lookup[w,axis,int(j),method]))
                    rows.append(dict(panel=w,axis=axis,direction=direction[loc][0],record=int(j),n=int(loc.sum()),
                         model=method,seed=seed,**result))
    assert len(checks)==162 and max(checks)<1.e-10,(len(checks),max(checks))
    groups=defaultdict(list)
    records=[]
    for r in rows:
        groups[r["panel"],r["axis"],r["direction"],r["record"],r["n"],r["model"]].append(r)
    def mean(subset,key):
        numbers=[float(v[key])for v in subset if v[key]!=""]
        return np.mean(numbers)if numbers else ""
    for key,sub in groups.items():
        assert len(sub)==(3 if key[-1].startswith("nn_")else 1)
        a=dict(zip(("panel","axis","direction","record","n","model"),key))
        records.append(dict(**a,initializations=len(sub),**{key:mean(sub,key)for key in METRICS}))
    summary=[]
    for panel in o.TRIALS:
        for axis in ("all","x","y","z"):
            use=[r for r in records if r["panel"]==panel and (axis=="all"or axis==r["axis"])]
            base={r["record"]:r["rms_N"]for r in use if r["model"]=="free_mean"}
            for m in sorted({r["model"]for r in use}):
                local=[r for r in use if r["model"]==m]
                assert len(local)==len(base)
                d=np.array([r["rms_N"]-base[r["record"]] for r in local])
                summary.append(dict(panel=panel,axis=axis,model=m,records=len(local),points=sum(r["n"]for r in local),
                    **{k:mean(local,k)for k in METRICS},better=int((d< -1.e-10).sum()),worse=int((d>1.e-10).sum()),
                    diff_free_N=d.mean(),worst_delta_N=d.max(),best_delta_N=d.min(),worst_N=max(v["rms_N"]for v in local)))
    for title,arr in (("trials",rows),("records",records),("summary",summary)):
        export(o.R/f"omx_{title}.csv",arr)
    models=[]
    for a,m,s in o.tasks():
        r=read(o.files(a,m,s)[1])
        if s:
            models.append(dict(axis=a,model=m,seed=s,parameters=r["parameters"],steps=r["updates"],weight=r["weights"]))
    export(o.R/"omx_models.csv",models)
    write(o.R/"omx_review.json",dict(source=signed(__file__),prior_rows=len(checks),max_gap_N=max(checks),
         locked=sha(o.R/"locked.json"),models=len(models),total_steps=sum(v["steps"]for v in models),
         trials=len(rows),records=len(records),summary=len(summary)))
    print("verified",len(checks),max(checks),len(rows),len(records),len(summary))


if __name__=="__main__":
    report()
