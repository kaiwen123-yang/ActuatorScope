"""Prepare actions without the post-switch suffix. Hold, tracking-only and tracking+information."""
from za_design import *
from mx_flow import DIR,Task,result,dep,verify
from mx_zkcontrol import tag
from qx_stats import export
import os,time,sys
from pathlib import Path
ROOTS=(4150031,4150032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
AF=ZA+("mx_zaoffer.py","mx_zkcontrol.py","qx_stats.py")
def decide(r,i,out):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    rows=[];prefixes=[];elapsed=[]
    for w in ws:
        a,b,c=prefix(s,m,w[0],r,i,0)
        start=time.perf_counter();q=offer(a,b,m)
        elapsed.append((time.perf_counter()-start)*1000.)
        rows.append(q);prefixes.append(c)
    z,score,info=map(np.stack,zip(*rows))
    assert z.shape==(3,3,44,6) and not z[:,0].any()
    assert np.isfinite(z).all()and np.isfinite(info).all()
    np.savez(out/"choices.npz",cmd=prefixes,z=z,score=score,info=info,ms=elapsed)
    result(dict(r=r,i=i,arms=3))
def close(out):
    a=[dict(np.load(dep(tag(r,i))/"choices.npz"))for r,i in GRID]
    x=np.stack([v["score"]for v in a]);z=np.stack([v["info"]for v in a])
    ms=np.stack([v["ms"]for v in a]);rows=[]
    err=abs(z[...,1]-z[...,2]);den=np.maximum(1.,abs(z[...,1]))
    for j,k in enumerate(("task","dual")):
        edited=x[:,:,j,2]>0
        g=x[:,:,j,1]
        rows.append(dict(rule=k,parents=144,choices=432,acted=int(edited.sum()),any=int(edited.any(1).sum()),
              all=int(edited.all(1).sum()),amplitude_mrad=float(np.median(x[:,:,j,2][edited]))*1000.,
              growth=int((g>0.).sum()),mean_growth=g.mean(),forecast_N=x[:,:,j,0].mean()))
    export(out/"activity.csv",rows)
    result(dict(n=144,checks=int(err.size),median_fd=float(np.median(err/den)),max_fd=float((err/den).max()),
                above1pct=int((err/den>.01).sum()),initial_info=z[...,0].mean(),cpu_ms=np.median(ms),
                peak_ms=ms.max(),includes_fd=True))
def plan():
    jobs={tag(r,i):Task("mx_zaoffer.py",(r,i),files=AF)for r,i in GRID}
    jobs["summary"]=Task("mx_zaoffer.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:decide(int(sys.argv[1]),int(sys.argv[2]),out)
