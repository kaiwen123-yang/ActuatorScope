"""Separate feasibility of a finite action menu from the ability to pick a good action."""
import os
from pathlib import Path
from mx_flow import Task,DIR,result,verify_graph,verify
from mx_jxproject import P_COUNT,CHUNK,METHODS,ROOT,P_FILES
from dx_contactctl import joint_contact,DRY
from base39 import export
import numpy as np
def summarize(y,names,seed,out):
    assert y.shape[3]==len(names) and names[0]=="stay"
    d=y[:,:,:,1:,:40]-y[:,:,:,0:1,:40]
    flags=joint_contact(y[:,:,:,1:,:40],y[:,:,:,0:1,:40])
    task=flags["task"].all(2);joint=flags["joint"].all(2)
    worse=(d[...,16:]>DRY).any(2)
    rms=~worse[...,:12].any(-1)
    peak=~worse[...,12:].any(-1)
    np.testing.assert_array_equal(joint,task&rms&peak)
    rows=[];violations=[]
    for label,passages in (("task",task),("task_rms",task&rms),("task_peak",task&peak),("joint",joint),
                 ("large",joint&(d[...,1]<-.01).all(2))):
        for i,name in enumerate(names[1:]):
            w=passages[...,i]
            rows.append(dict(metric=label,method=name,n=len(y),futures=w.size,passes=int(w.sum()),both=int(w.all(1).sum())))
        rows.append(dict(metric=label,method="hindsight",n=len(y),futures=len(y)*2,
            passes=int(passages.any(-1).sum()),both=int(passages.all(1).any(-1).sum())))
    for i,name in enumerate(names[1:]):
        f=worse[:,:,i]
        for j in range(24):
            violations.append(dict(method=name,quantity=("rms_A","rms_Nm","peak_A","peak_Nm")[j//6],
                 axis=j%6+1,futures=len(y)*2,increases=int(f[...,j].sum()),maximum=d[:,:,:,i,16+j].max()))
    export(out/"menu.csv",rows);export(out/"axis.csv",violations)
    result(dict(seed=seed,parents=len(y),methods=len(names)-1,hindsight=int(joint.any(-1).sum()),
        common=int(joint.all(1).any(-1).sum()),n=2*len(y)))
def plan():
    verify_graph("jxproject",True)
    return {"summary":Task("mx_jxlimits.py",(),files=P_FILES+("mx_jxproject.py",DIR/"jxproject/summary/done.json"))}
if __name__=="__main__":
    y=np.concatenate([np.load(verify(DIR/"jxproject"/f"t{i}")/"test.npz")["y"]for i in range(0,P_COUNT,CHUNK)])
    summarize(y,METHODS,ROOT,Path(os.environ["MX_OUT"]))
