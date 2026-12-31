"""Check both reduced-coordinate implementations on known and withheld drive families."""
from zv_fast import compute,packet
from zv_engine import EF,Resident,lift60
from zu_search import problem,solve,collect,load_control,weigh,models,ensemble,sw_sample,plant
from mx_ztpeaks import peaks
from zs_basis import matrix
from mx_flow import Task,result
from pathlib import Path
from time import perf_counter
from qx_stats import export
import numpy as np,os
def check(out):
    m=load_control(["fuse"]);w=weigh()[0][0]
    o=ensemble("joint");f=models("tangent")
    engine=Resident(ensemble("joint"),models("tangent"))
    data=[]
    for i in range(24):
        r=4110013;tap=2*((i//4)%2)
        s=sw_sample(r,i);a,d=collect(s,m,w,r,i,tap)
        start=perf_counter();p=problem(a,d,o,f);old=perf_counter()
        q=compute(packet(a,d,o),f);new=perf_counter()
        z=compute(packet(a,d,engine,True),engine,accelerated=lift60)
        gpu=perf_counter()
        before=p[-1];after=q[-1];resident=z[-1]
        diff=lambda x,y:float(abs(x-y).max())
        rel=lambda x,y:float(np.linalg.norm(x-y)/max(1.e-8,np.linalg.norm(y)))
        peak,jac,*_=peaks(p[0][0])
        rows=diff(before["response"],after["response"])
        W=diff(p[2]@matrix(),q[2]);time=diff(peak,after["integrated"][:,30:43])
        grad=diff(jac,after["pkgrad"])
        for item,x in ((p,before),(q,after),(z,resident)):
            assert x["response"].shape==(4,30,60)
        edits=[solve(t,dict(G=t[-1]["response"][0]),mode="legacy",kind="equal")["z"]for t in (p,q,z)]
        a0=diff(edits[0],edits[1]);a1=diff(edits[0],edits[2])
        data.append(dict(parent=i,tap=tap,raw_ms=(old-start)*1000,project_ms=(new-old)*1000,
             gpu_ms=(gpu-new)*1000,response=rows,curve=W,peak=time,grad=grad,edit_rad=a0,
             device_G=rel(resident["response"],before["response"]),device_rad=a1))
        plant.robot.cache_clear()
    assert max(max(d[k]for k in ("response","curve","peak","grad"))for d in data)<1.e-7
    export(out/"parity.csv",data)
    result(dict(n=len(data),device_changed=sum(d["device_rad"]>1.e-6 for d in data),
             reduced_changed=sum(d["edit_rad"]>1.e-6 for d in data),
             **{"max_"+k:max(d[k]for d in data)for k in ("response","curve","peak","grad","edit_rad","device_rad","device_G")}))
def plan():return {"compare":Task("mx_zvparity.py",files=EF+("qx_stats.py",),gpu=6500)}
if __name__=="__main__":check(Path(os.environ["MX_OUT"]))
