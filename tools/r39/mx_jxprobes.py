"""Paired finite action perturbations under real simulated feedback. No score labels at deployment."""
import os,sys,json
from pathlib import Path
from mx_flow import Task,dep,verify_graph,result
from jx_transfer import *

def chunks(part):return [part+str(i)for i in range(0,SPLITS[part][1],B_SENS)]
def collect(part,first,out):
    models=load_control(["fuse"])
    frames=[];labels=[]
    for i in range(first,first+B_SENS):
        x,y=experiment(part,i,models)
        frames.append(x);labels.append(y);print(i,flush=True)
    d=pack(frames);t=pack(labels)
    assert all(np.isfinite(v).all()for v in (*d.values(),*t.values()))
    save(out/"permitted.npz",**d)
    save(out/"responses.npz",**t)
    result(dict(part=part,first=first,n=B_SENS,ids=t["id"].tolist()))

def finish():
    groups={}
    for part,(seed,n)in SPLITS.items():
        ids=sum([json.loads((dep(k)/"result.json").read_text())["ids"]for k in chunks(part)],[])
        assert len(set(ids))==len(ids)==n
        if part=="fit":assert all(i%4<2 for i in ids)
        groups[part]=dict(seed=seed,n=n,families=np.bincount(np.array(ids)%4,minlength=4).tolist(),
                   directions=n*K_SENS,paired_episodes=n*K_SENS*2)
    result(dict(group=groups,amplitude=STEP_SENS,knots=8,dimensions=48,activation_ms=1250))
def plan():
    for k in ("jxcal2","jxparts","jxforks"):verify_graph(k,True)
    jobs={k:Task("mx_jxprobes.py",(part,int(k[len(part):])),files=SENS_F)for part in SPLITS for k in chunks(part)}
    jobs["summary"]=Task("mx_jxprobes.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1]
    if key=="summary":finish()
    else:collect(key,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
