"""Exploratory, same-seed reported feedback sensitivity using paired noise."""
import json,os,sys,numpy as np
from pathlib import Path
from zm_loop import run,sw_sample,load_control,weigh,plant,LOOP,RULES
from mx_flow import Task,DIR,verify,dep,result
from qx_stats import export
from mx_zkcontrol import tag,ROOTS
from dx_contactctl import joint_contact
GRID=tuple((r,i)for r in ROOTS for i in range(72))
def collect(r,i,out):
    m=load_control(["fuse"]);w=weigh()[0][0];s=sw_sample(r,i)
    t=tag(r,i)
    z=dict(np.load(verify(DIR/"zkcontrol"/t)/"plans.npz"))
    y0=np.load(verify(DIR/"zkcontrol"/("run"+t))/"y.npz")["y"]
    terms=[];gap=[]
    for rep in (0,1):
        rows=[]
        for arm in (0,4):
            y=[run(s,m,w,r,i,k,rep,2,z["move"][0,arm])[0]for k in RULES]
            gap.append(abs(y[0]-y0[0,rep*2,arm]).max());rows.append(y)
        terms.append(rows)
    assert np.isfinite(terms).all() and max(gap)<1.e-9
    np.savez(out/"score.npz",y=terms);result(dict(root=r,i=i,gap=max(gap),calls=4*len(RULES)))
def aggregate(out):
    y=np.stack([np.load(dep(tag(r,i))/"score.npz")["y"]for r,i in GRID])
    b=y[:,:,:1,:1];d=y-b;f=joint_contact(y,b)
    rows=[]
    for arm,k in enumerate(("control","plus")):
        for j,a in enumerate(RULES):
            x=d[:,:,arm,j];step=x[...,16:]>1.e-7;u=step.any(1)
            win=lambda q:int(q[:,:,arm,j].all(1).sum())
            rows.append(dict(menu=k,rule=a,n=len(y),task=win(f["task"]),joint=win(f["joint"]),
                        large=win(f["joint"]&(d[...,1]<-.01)),
                        over5=int(f["over5"][:,:,arm,j].any(1).sum()),effort=int((~u.any(1)).sum()),
                        full=-x[:,:,0].mean(),slide=-x[:,:,1].mean(),xy=-x[:,:,2].mean(),
                        avg_bad=u.sum(1).mean(),j1T=int(u[:,6].sum()),j6T=int(u[:,11].sum())))
    export(out/"loop.csv",rows);result(dict(roots=ROOTS,n=len(y),calls=len(y)*4*len(RULES)))
def plan():
    jobs={tag(r,i):Task("mx_zmloop.py",(r,i),files=LOOP+("mx_zkcontrol.py","qx_stats.py",
        DIR/"zkcontrol"/tag(r,i)/"done.json",DIR/"zkcontrol"/("run"+tag(r,i))/"done.json"))for r,i in GRID}
    jobs["summary"]=Task("mx_zmloop.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":aggregate(out)
    else:collect(int(sys.argv[1]),int(sys.argv[2]),out)
