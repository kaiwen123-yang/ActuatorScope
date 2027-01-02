"""Four-task episodes. One apparatus per parent, shared across task, gain and preparation."""
from tl_plant import (TASKS,GROUP,STRIDE,LENGTH,SEEN,UNSEEN,pack,parent,population,SRC,np)
from mx_flow import TOP,DIR,Task,verify,dep,result
from qx_stats import export
import json,sys,os
from pathlib import Path
FILES=tuple(dict.fromkeys(SRC+("mx_tlroll.py","qx_stats.py",TOP/"experiments/r39/tl_design.md")))
def groups(g):
    return [(r,j)for r,n in GROUP[g]for j in range(0,n,STRIDE)]
def name(r,j):return "r%d_i%d"%(r,j)
def receipt(r,i):return DIR/"tlroll"/name(r,i//STRIDE*STRIDE)/"done.json"
def chunks():
    return [(k,r,j)for k in ("fit","cal","dev")for r,j in groups(k)]
def plan():
    q={name(r,j):Task("mx_tlroll.py",(k,r,j),files=FILES)for k,r,j in chunks()}
    q["summary"]=Task("mx_tlroll.py",("summary",),tuple(q));return q
def run(g,r,j,out):
    d=pack([parent(r,t,g)for t in range(j,j+STRIDE)])
    assert d["x"].shape==(STRIDE,4,2,3,76,98)
    assert np.isfinite(d["physics"]).all()
    A=d["physics"];Y=d["y"]
    M=A[...,:36].reshape(*A.shape[:-1],6,6);J=A[...,48:].reshape(*A.shape[:-1],3,6)
    lhs=np.einsum("...ij,...j->...i",M,Y[...,16:])+A[...,36:42]+A[...,42:48]*Y[...,:6]
    rhs=Y[...,6:12]+np.einsum("...ji,...j->...i",J,Y[...,12:15])
    diff=(lhs-rhs).astype(float)
    n=np.array(LENGTH)*STRIDE*2*3*6
    residual=(diff**2).sum((0,2,3,4,5))/n
    assert np.isfinite(residual).all()
    np.savez(out/"data.npz",**d)
    result(dict(group=g,root=r,first=j,n=STRIDE,calls=STRIDE*24,ms=STRIDE*sum(LENGTH)*6*50,
           residual=residual.tolist(),largest=abs(diff).max((0,2,3,4,5)).tolist(),
           limited=d["interval"][...,-1].sum((0,2,3,4)).astype(int).tolist()))
def grade(out):
    raw=[json.loads((dep(name(r,j))/"result.json").read_text())for g,r,j in chunks()]
    a=[]
    for group in GROUP:
        rows=[q for q in raw if q["group"]==group]
        for j,k in enumerate(TASKS):
            a.append(dict(split=group,task=k,n=sum(t["n"]for t in rows),
                  episodes=sum(t["calls"]for t in rows)//4,intervals=sum(t["n"]for t in rows)*6*LENGTH[j],
                  residual_mNm=1.e3*np.sqrt(np.mean([t["residual"][j]for t in rows])),
                  worst_mNm=1.e3*max(t["largest"][j]for t in rows),
                  saturated_intervals=sum(t["limited"][j]for t in rows)))
    export(out/"dynamics.csv",a)
    result(dict(parents=sum(t["n"]for t in raw),calls=sum(t["calls"]for t in raw),ms=sum(t["ms"]for t in raw),parts=len(raw)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),out)
