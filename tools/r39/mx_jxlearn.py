"""Fixed-seed, fixed-step training and sealed predictions on new E/M pilot parents."""
from jx_response import *
import os,sys,json
from pathlib import Path
from mx_flow import dep,Task,result,verify_graph
from base39 import export
from dx_duet import save
from scipy.stats import t as student
def nid(k,s):return k+"_"+str(s)
def fit(k,s,out):
    t=time.perf_counter()
    stats,w,logs,gap,n=fit_response(k,s)
    save(out/"stats.npz",**stats);save(out/"weights.npz",**w);save(out/"loss.npz",trace=logs)
    result(dict(method=k,seed=s,updates=len(logs),parents=360,tail=float(logs[-100:].mean()),max_gap=gap,params=n,
                seconds=time.perf_counter()-t))

def predict(k,out):
    d=matrices("check",False);forecasts=[];basis=[]
    for s in SENS_SEEDS:
        source=dep(nid(k,s))
        stats=dict(np.load(source/"stats.npz"))
        w=dict(np.load(source/"weights.npz"))
        values=materialize(w,transform_data(d,stats),k)*stats["s"][:,None]
        forecasts.append(values);basis.append(stats["s"])
    save(out/"forecast.npz",pred=np.stack(forecasts),s=basis[0])
    result(dict(key=k,forecasts=len(forecasts)))

CATEGORIES={"force":[0,1],"motion":[2,3],"peak":[4],"current_rms":list(range(6,12)),
   "torque_rms":list(range(12,18)),"current_peak":list(range(18,24)),"torque_peak":list(range(24,30))}
def grade(out):
    d=matrices("check",False);b=matrices("check",True)
    target=b["delta"].transpose(0,2,1)
    results={"model":d["slope"][None]}
    for k in HEADS:
        z=dict(np.load(dep("output_"+k)/"forecast.npz"));results[k]=z["pred"]
    scale=z["s"]
    out0={};rows=[];tests=[];pairs=[];individual=[]
    for k,estimate in results.items():
        avg=estimate.mean(2)
        pred=avg@d["v"].transpose(0,2,1)
        rmse=np.sqrt(((pred-target)**2).mean(-1))
        correct=(pred*target>0.)
        # Penalize a missed zero prediction by the actual response magnitude.
        sign=(abs(target)*(~correct)/scale[:,None]).mean(-1)
        for group,idx in (("all",np.arange(len(target))),("new_family",np.flatnonzero(b["id"]%4>=2))):
            for cat,cols in CATEGORIES.items():
                r=rmse[:,idx][:,:,cols];s=sign[:,idx][:,:,cols]
                v=(r/scale[cols]).mean((0,2))
                out0[(k,group,cat)]=(v,s.mean((0,2)))
                rows.append(dict(method=k,group=group,category=cat,n=len(idx),
                    normalized_rmse=v.mean(),absolute_rmse=r.mean(),wrong_sign=s.mean()))
                for a,seed in enumerate(SENS_SEEDS if k!="model"else [0]):
                    individual.append(dict(method=k,group=group,category=cat,n=len(idx),seed=seed,
                         normalized_rmse=(r[a]/scale[cols]).mean(),absolute_rmse=r[a].mean(),wrong_sign=s[a].mean()))
    for a,b0 in (("conditioned","model"),("conditioned","row"),("conditioned","direct"),("row","model")):
        for group in ("all","new_family"):
            for c in CATEGORIES:
                for i,metric in enumerate(("normalized_rmse","wrong_sign")):
                    x=out0[a,group,c][i]-out0[b0,group,c][i]
                    tests.append((dict(method=a,reference=b0,group=group,category=c,metric=metric),x))
    for meta,x in tests:
        h=student.ppf(1.-.025/len(tests),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
        pairs.append(dict(**meta,n=len(x),delta=x.mean(),lo=x.mean()-h,hi=x.mean()+h,lower=int((x<0).sum())))
    for name,table in (("results",rows),("pairs",pairs),("seeds",individual)):export(out/(name+".csv"),table)
    fits=[json.loads((dep(nid(k,s))/"result.json").read_text())for s in SENS_SEEDS for k in HEADS]
    result(dict(seed=SPLITS["check"][0],parents=len(target),tests=len(tests),fits=fits,
            scale=scale.tolist(),order=FD_METRICS))

def plan():
    verify_graph("jxprobes",True)
    jobs={nid(k,s):Task("mx_jxlearn.py",("fit",k,s),files=JG_FILES,gpu=2100)for s in SENS_SEEDS for k in HEADS}
    for k in HEADS:jobs["output_"+k]=Task("mx_jxlearn.py",("test",k),tuple(nid(k,s)for s in SENS_SEEDS))
    jobs["summary"]=Task("mx_jxlearn.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade(out)
    elif k=="fit":fit(sys.argv[2],int(sys.argv[3]),out)
    else:predict(sys.argv[2],out)
