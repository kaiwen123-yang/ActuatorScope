"""Freeze synchronized trajectory inputs on disjoint physical systems, without their scored outcomes."""
from mx_ujbase import (F,TOP,DIR,Task,make,tag,chunk,Path,verify,dep,result,setup,load_all,loadnets,T)
import os,sys,json
import numpy as np

COHORTS={"fit":((4800011,384),),"cal":((4800021,96),),"dev":((4800031,72),(4800032,72))}
def panel(split):
    return tuple((r,i)for r,n in COHORTS[split]for i in range(n*2)if (i%4>=2)==(split=="dev"))
FIT,CAL,DEV=map(panel,COHORTS)
POP=FIT+CAL+DEV
assert len(POP)==len(set(POP))==624
TF=F+("mx_ujbase.py","mx_tbbase.py","mx_flow.py","qx_queue.py",TOP/"experiments/r39/tb_design.md",DIR/"ujbase/summary/done.json")
def group(r,i):return chunk(POP.index((r,i))//3*3)
def asset(r,i):return DIR/"tbbase"/group(r,i)/"done.json"
def read(r,i,keys=None):
    with np.load(verify(asset(r,i).parent)/(tag(r,i)+".npz"))as f:
        return {k:f[k]for k in (f.files if keys is None else keys)}
def plan():
    jobs={chunk(j):Task("mx_tbbase.py",(j,),files=TF)for j in range(0,len(POP),3)}
    jobs["summary"]=Task("mx_tbbase.py",("summary",),tuple(jobs))
    return jobs
def execute(j,out):
    setup(66742);m=load_all();nets=loadnets();gaps=[];amplitudes=[]
    for r,i in POP[j:j+3]:
        d,b=make(r,i,nets,m)
        assert d["cmd"].shape==(3,25,6)
        assert all(np.isfinite(v).all() for v in d.values())
        assert not (d["alpha"]@T.T)[...,:30].any()
        amplitudes.append(abs(d["alpha"]@T.T).max(-1))
        gaps.append(b["gap"])
        np.savez(out/(tag(r,i)+".npz"),**d)
    result(dict(n=len(gaps),gap=max(gaps),nonzero=int((np.asarray(amplitudes)>1.e-10).sum()),peak=float(np.max(amplitudes))))
if __name__=="__main__":
    if sys.argv[1]=="summary":
        a=[json.loads((dep(chunk(j))/"result.json").read_text()) for j in range(0,len(POP),3)]
        n=sum(x["n"]for x in a);assert n==624
        result(dict(n=n,roots=COHORTS,nonzero=sum(x["nonzero"]for x in a),peak=max(x["peak"]for x in a),gap=max(x["gap"]for x in a)))
    else:execute(int(sys.argv[1]),Path(os.environ["MX_OUT"]))
