"""Adjoint versus reverse-mode AD and two physical steps, under the same legal history."""
from zq_lift import FAMILIES,Recurrence,group,L_FILES,cost
from mx_zltrial import GRule
from zp_move import (sw_sample,plant,collect,record,linearize,load_control,weigh,ensemble,sim,wave)
from qx_stats import export
from mx_flow import Task,result
from pathlib import Path
import os,numpy as np
def run(out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint")
    models=[group(k)for k in FAMILIES];rows=[]
    for i in range(24):
        r=4090013;s=sw_sample(r,i)
        a,d=collect(s,m,w,r,i,0)
        v,ctx,*_=record(a,d,nets)
        raw,W=linearize(v)
        z=np.random.default_rng([51121,i]).normal(size=(39,6))
        z[:5]=0.
        steps=(1.e-7,5.e-8)
        u=np.stack([np.zeros_like(z),z*.0002,-z*.0001]+[k*q*z for k in steps for q in (1.,-1.)])
        x=np.stack([wave(sim(v,t,log=True)["h"],v["args"][4])for t in u])
        for method,reader in zip(FAMILIES,models):
            a0=Recurrence(ctx,raw,W,reader);a1=GRule(ctx,raw,W,reader)
            err=abs(a0.forecast(x,u)-a1.forecast(x,u)).max()
            A=a0.approx["G"][:,:234];B=a1.approx["G"][:,:234]
            rel=lambda a,b:np.linalg.norm(a-b)/max(1.e-10,np.linalg.norm(b))
            t=cost(a0.forecast(x,u))
            for j,step in enumerate(steps):
                fd=(t[3+j*2]-t[4+j*2])/(2*step)
                g=A@z.ravel()
                rows.append(dict(index=i,method=method,step=step,forward=err,
                      ad=rel(A,B),task_fd=rel(g[:4],fd[:4]),all_fd=rel(g,fd)))
        plant.robot.cache_clear()
    assert np.isfinite([list(t.values())[2:]for t in rows]).all()
    export(out/"checks.csv",rows)
    result(dict(parents=24,max_forward=max(t["forward"]for t in rows),max_ad=max(t["ad"]for t in rows),
                 failures=sum(t["all_fd"]>.01 for t in rows)))
def plan():return {"compare":Task("mx_zqjac.py",files=L_FILES+("qx_stats.py",))}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
