"""Lock the two development parents and replay every available large method on fresh futures."""
import json,sys,os,numpy as np
from pathlib import Path
from mx_zmtrial import TAGS,tag,sw_sample,weigh,load_control,episode,wrap,joint_contact,ACCESS
from mx_flow import Task,result,dep,verify,DIR
from qx_stats import export
CASES=((4100031,32,(0,2,3,4,5,6,11)),(4100032,57,(0,3,7)))
def block(c,k,out):
    r,i,ids=CASES[c];t=tag(r,i)
    with np.load(verify(DIR/"zmtrial"/t)/"legal.npz")as data:z=data["z"][:,ids]
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    y=np.stack([[[[episode(s,m,w[0],r,i,z=wrap(q),rep=rep,sub=sub)["y"]for q in v]for sub in (2,4)]
                 for w,v in zip(ws,z,strict=True)]for rep in (k,k+1)])
    if not k:
        a=np.load(verify(DIR/"zmtrial"/("act"+t))/"trial.npz")["y"][:,:,ids]
        np.testing.assert_array_equal(a.reshape(3,2,2,len(ids),40).transpose(1,0,2,3,4),y)
    np.savez(out/"x.npz",y=y);result(dict(n=y[...,0].size))
def summary(out):
    rows=[];calls=0;why=[]
    for c,(r,i,indices)in enumerate(CASES):
        v=np.concatenate([np.load(dep(f"m{c}_{t}")/"x.npz")["y"]for t in range(0,66,2)])
        calls+=v[...,0].size;z=v[2:]
        for j,k in enumerate(indices[1:],1):
            b=z[:,:,:,0];y=z[:,:,:,j];mask=joint_contact(y,b)
            allq=lambda v:int(v.all((1,2)).sum())
            g=b[...,1]-y[...,1]
            rows.append(dict(root=r,parent=i,method=TAGS[k],futures=len(z),task=allq(mask["task"]),joint=allq(mask["joint"]),
                large=allq(mask["joint"]&(g>.01)),over5=int(mask["over5"].any((1,2)).sum()),min_N=g.min(),mean_N=g.mean()))
            for h in [0,1,2,3,4,5,6,*range(16,40)]:
                d=y[...,h]-b[...,h];q=d>=-1.e-7 if h<2 else d>1.e-7
                if q.any():why.append(dict(root=r,parent=i,method=TAGS[k],channel=h,n=int(q.any((1,2)).sum()),worst=d.max()))
    export(out/"future.csv",rows)
    if why:export(out/"reasons.csv",why)
    result(dict(n=2,calls=calls))
def plan():
    jobs={}
    for c,(r,i,indices)in enumerate(CASES):
        t=tag(r,i)
        for k in range(0,66,2):
            jobs[f"m{c}_{k}"]=Task("mx_zmextra.py",(c,k),files=ACCESS+("mx_zmtrial.py",
                DIR/"zmtrial"/t/"done.json",DIR/"zmtrial"/("act"+t)/"done.json"))
    jobs["summary"]=Task("mx_zmextra.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary(out)
    else:block(int(sys.argv[1]),int(sys.argv[2]),out)
