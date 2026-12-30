"""Compare learned and analytic row orientation on new feedback systems."""
import sys,os,json
from pathlib import Path
from scipy.stats import t as student
from mx_flow import dep,Task,result,verify_graph
from jx_angles import *
from dx_duet import save
from base39 import export

def train(key,seed,out):
    a=learn_x(key,seed)
    save(out/"weights.npz",**a["w"]);save(out/"stats.npz",**a["s"]);save(out/"curve.npz",v=a["loss"])
    result(dict(method=key,seed=seed,n=XS["fit"][1],steps=len(a["loss"]),parameters=a["params"],
                maximum_gap=a["err"],tail=float(a["loss"][-40:].mean())))
def forecast(key,out):
    estimates=corrected(read_x("check","permitted"),read_angle(key),key)
    save(out/"forecast.npz",values=estimates)
    result(dict(method=key,n=estimates.shape[1]))
def score(out):
    d=read_x("check","permitted")
    val={"model":unit(d["slope"].mean(1))}
    for k in ANG_ROLES:
        mat=np.load(dep("predict_"+k)/"forecast.npz")["values"]
        val[k]=unit(mat.mean((0,2)))
    target=read_x("check","target")
    truth=unit(target["truth"]);ok=norm(target["truth"])[...,0]>1.e-10
    tables=[];pairs=[];tests=[]
    for tag,idx in (("all",np.arange(len(truth))),("new_family",np.flatnonzero(target["id"]%4>=2))):
        for cat,cols in ANG_GROUPS.items():
            mask=ok[idx][:,cols]
            use=mask.any(1);u={}
            for key,p in val.items():
                cosine=(truth*p).sum(-1)[idx][:,cols]
                v=(cosine*mask).sum(-1)[use]/mask.sum(-1)[use]
                tables.append(dict(group=tag,measure=cat,method=key,total=len(idx),active_parents=len(v),
                   active_rows=int(mask.sum()),mean_cosine=v.mean(),negative=int(((cosine<0)&mask).sum()),
                   missing=int(((norm(p[idx][:,cols])[...,0]<1.e-10)&mask).sum())))
                u[key]=v
            for k,b in (("memory","model"),("memory","direct"),("memory","shared"),("shared","model")):
                tests.append((dict(group=tag,measure=cat,method=k,reference=b),u[k]-u[b]))
    for info,v in tests:
        h=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**info,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h,higher=int((v>0).sum())))
    export(out/"directions.csv",tables);export(out/"pairs.csv",pairs)
    fits=[json.loads((dep(ang_id(k,s))/"result.json").read_text())for k in ANG_ROLES for s in ANG_SEEDS]
    result(dict(seed=XS["check"][0],parents=len(truth),tests=len(tests),training=fits))
def plan():
    verify_graph("jxmatrix",True)
    jobs={ang_id(k,s):Task("mx_jxangles.py",("fit",k,s),files=ANG_FILES,gpu=2200)for s in ANG_SEEDS for k in ANG_ROLES}
    for k in ANG_ROLES:jobs["predict_"+k]=Task("mx_jxangles.py",("predict",k),tuple(ang_id(k,s)for s in ANG_SEEDS))
    jobs["summary"]=Task("mx_jxangles.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":train(sys.argv[2],int(sys.argv[3]),out)
    elif key=="predict":forecast(sys.argv[2],out)
    else:score(out)
