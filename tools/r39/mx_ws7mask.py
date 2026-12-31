"""Verify every remaining 3 x 4 x 4 time split under the same registered apparatus envelopes.
The old 49-action mask must match point for point when both braking levels coincide."""
from ws7_grid import ROOTS,ROOTS0,STEP,COUNT,F,which,origin,admissible,torch,np,DIR,verify
from mx_flow import Task,result,dep
from pathlib import Path
from qx_stats import export
from jx_state import setup
import os,sys,json,time
S=F+("mx_ws7mask.py",DIR/"ws7prep/summary/done.json")
def chunks():return [(r,j)for r in (*ROOTS0,*ROOTS)for j in range(0,COUNT,4*STEP)]
def work(r,j,out):
    setup(64921);start=time.perf_counter();counts=[];diff=[];calls=0;valid=0;expanded=0
    for h in range(j,j+4*STEP,STEP):
        d=origin(r,j,h)
        ok,u,g,n=admissible(d)
        assert ok.shape==(STEP,7,7,7)and ok.any((1,2,3)).all()
        counts.append(u);diff.append(g);calls+=n
        np.savez(out/(which(r,h)+".npz"),mask=ok)
        a=d["valid"].sum(1);b=ok.sum((1,2,3))
        assert np.all(b>=a)
        valid+=int(a.sum());expanded+=int((b>a).sum())
    result(dict(root=r,start=j,n=4*STEP,old=valid,expanded=expanded,retained=np.sum(counts,0).tolist(),
          gap=max(diff),calls=calls,peak_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start))
def plan():
    q={which(r,j):Task("mx_ws7mask.py",(r,j),files=S+(DIR/("wwbase"if r in ROOTS0 else "ws7prep")/which(r,j)/"done.json",),
           gpu=6200)for r,j in chunks()}
    q["summary"]=Task("mx_ws7mask.py",("summary",),tuple(q))
    return q
def close(out):
    rows=[]
    for rs in (ROOTS0,ROOTS):
        z=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in chunks()if r in rs]
        keep=np.sum([x["retained"]for x in z],0)
        rows.append(dict(first=rs[0],second=rs[1],n=sum(u["n"]for u in z),old=sum(u["old"]for u in z),
              expanded=sum(u["expanded"]for u in z),**dict(zip(("initial","additional225","additional825","additional1149"),keep)),
              gap=max(u["gap"]for u in z),calls=sum(u["calls"]for u in z)))
    export(out/"retained.csv",rows)
    result(dict(n=sum(a["n"]for a in rows),calls=sum(a["calls"]for a in rows),gap=max(a["gap"]for a in rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
