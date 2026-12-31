"""Precommit the BC directions, then score their signed differences, without invoking the plant."""
from mx_zwfit import *
from mx_zwpilot import grade
from zw_data import dataset,features,target
from qx_stats import export
from mx_flow import dep
import json
WF2=FF+("mx_zwpilot.py","mx_zwgrade.py","qx_stats.py")+tuple(
           DIR/"zwfit"/key(k,j)/"done.json"for k in MODES for j in SEEDS)
def inferred(k,out):
    setup(53255);models=load(k,"cuda")
    for panel in ("cal","dev"):
        # Read only signed planning arrays; do not load actual outcomes for inference.
        from zs_read import subset
        a=[]
        for p in subset(panel):
            f=verify(DIR/"zsdata"/("p"+p))
            with np.load(f/"legal.npz")as u:a.append({s:u[s] for s in ("aux","q","scale","response","h","ref","corrected","past","base")})
        x={s:np.concatenate([v[s]for v in a])for s in a[0]};data=features(x,k!="equal")
        z=proposed(data,models,"cuda")
        np.savez(out/(panel+".npz"),v=z["v"],c=z["c"],L=data["L"])
    result(dict(mode=k))
def report(out):
    train=[];status=[]
    for k in MODES:
        for s in SEEDS:train.append(json.loads((verify(DIR/"zwfit"/key(k,s))/"result.json").read_text()))
    for part in ("cal","dev"):
        x,t=dataset(part);n=len(x["h"])
        for k in MODES:
            q=np.load(dep(k)/(part+".npz"));v=q["v"]
            y=target(t,q)
            for group,idx in (("all",np.arange(n)),("unseen",np.flatnonzero(np.arange(n)%4>=2))):
                if group=="unseen"and part!="dev":continue
                status.append(dict(part=part,group=group,method=k,**grade(v[idx],tuple(a[idx]for a in y))))
    export(out/"training.csv",train);export(out/"directions.csv",status)
    result(dict(fits=len(train),steps=sum(v["steps"]for v in train),panels=["cal","dev"],modes=MODES))
def plan():
    f=WF2+files("cal")+files("dev")
    jobs={k:Task("mx_zwgrade.py",(k,),files=f,gpu=5200)for k in MODES}
    jobs["summary"]=Task("mx_zwgrade.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":report(out)
    else:inferred(k,out)
