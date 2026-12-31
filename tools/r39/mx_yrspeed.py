"""Paired solver check outside online timing. Identical graph and projected direction required, with timings paired."""
from yr_fast import *
from mx_ylbank import read,POP,asset
from mx_core import Geometry
from mx_flow import TOP,verify,dep,result,Task
from qx_stats import export
from pathlib import Path
from time import perf_counter as now
import numpy as np,sys,json
S=mx_ymcheck.S+("yr_fast.py","mx_yrspeed.py","mx_ymclock.py","mx_ylbank.py","lh_freedom.py","dx_activeqp.cpp","wa_solver.py",
     DIR/"ymclock/clock/done.json",TOP/"experiments/r39/yr_faster.md")
N=48
def jobs():return range(0,len(POP),N)
def key(j):return "c"+str(j)
def verify_block(j,out):
    kernel();items=[];rng=np.random.default_rng(68890+j)
    for r,i in POP[j:j+N]:
        d=read(r,i)
        for h in range(3):
            x={k:v[h]for k,v in d.items()};geo=Geometry(x["q"][0])
            for mode in ("coarse","peak_off"):
                A={};D={}
                for k in rng.permutation(2):
                    call=(yl_policy.fields,fields)[k]
                    t=now();A[k]=call(x,geo,mode);D[k]=(now()-t)*1000.
                error=float(abs(A[0][0]-A[1][0]).max());gap=float(abs(A[0][1]-A[1][1]).max())
                assert error<1.e-9 and gap<1.e-7,(r,i,h,mode,error,gap)
                items.append([D[0],D[1],error,gap,A[1][1][1]])
    z=np.array(items)
    np.savez(out/"audit.npz",z=z)
    result(dict(n=len(z),gap=z[:,2].max(),proof=z[:,3].max()))
def plan():
    q={key(j):Task("mx_yrspeed.py",(j,),files=S+tuple(asset(r,i)for r,i in POP[j:j+N]))for j in jobs()}
    q["summary"]=Task("mx_yrspeed.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        z=np.concatenate([np.load(dep(key(j))/"audit.npz")["z"]for j in jobs()])
        export(out/"solver.csv",[dict(mode=k,n=len(z),median=np.median(z[:,i]),p95=np.quantile(z[:,i],.95),
          worst=z[:,i].max())for i,k in enumerate(("reference","reuse"))])
        result(dict(n=len(z),max_output=float(z[:,2].max()),max_proof=float(z[:,3].max()),valid=int(z[:,4].sum()),
              median_saved=float(np.median(z[:,0]-z[:,1])),faster=int((z[:,1]<z[:,0]).sum())))
    else:verify_block(int(sys.argv[1]),out)
