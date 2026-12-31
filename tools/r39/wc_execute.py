"""Evaluate the one-period-latency question in two independent, disjoint roots."""
import json,sys,os,numpy as np
from pathlib import Path
from wc_locked import PRE,P,FILES,process,params,OBS
from mx_flow import Task,DIR,dep,result,verify
from qx_stats import export
ROOTS=(4210031,4210032)
N=2048
STEP=128
REPS=32
MODES=("delayed","immediate","own")
def tag(k):return "p"+str(k).zfill(4)
def run(i,j,out):
    r=ROOTS[i]
    data=params(r,N)[j:j+STEP]
    eta=np.random.default_rng([r,j,62807]).normal(size=(len(data),2,REPS,4,2))
    z,p,details=process(data,eta)
    np.savez(out/"policies.npz",**p)
    np.savez(out/"estimates.npz",**z)
    result(dict(root=r,first=j,**details))
def close(i,out):
    rows=[]
    for j in range(0,N,STEP):
        x=json.loads((dep(tag(j))/"result.json").read_text())
        assert x["root"]==ROOTS[i]and x["first"]==j and x["n"]==STEP
        rows.append(x)
    result(dict(root=ROOTS[i],n=sum(x["n"]for x in rows),branches=sum(x["branches"]for x in rows),
                max_error=max(x["maxerr"]for x in rows),peak_memory_mb=max(x["memory_mb"]for x in rows),
                preparation_s=sum(x["prepare_s"]for x in rows),sum_elapsed=sum(x["seconds"]for x in rows)))
def plan_for(i):
    assert i in (0,1)
    script=("mx_wcfirst.py","mx_wcsecond.py")[i]
    jobs={tag(j):Task(script,(j,),files=FILES+("wc_execute.py",),gpu=14500)for j in range(0,N,STEP)}
    jobs["summary"]=Task(script,("summary",),tuple(jobs))
    return jobs
def cli(i):
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(i,out)
    else:run(i,int(sys.argv[1]),out)
