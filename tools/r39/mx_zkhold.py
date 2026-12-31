"""Re-execute the newly seen stable large proposals on additional futures. Never change their tape."""
from mx_zkcontrol import ARMS,ROOTS,tag
from zk_solve import load_control,weigh,simulated,sw_sample,joint_contact
from mx_flow import DIR,verify,Task,dep,result
from qx_stats import export
from pathlib import Path
import os,numpy as np,sys,json
CASES=((4080031,9,4),(4080032,33,6))
def block(i,t,out):
    r,j,k=CASES[i];q=tag(r,j);path=verify(DIR/"zkcontrol"/q)
    v=np.load(path/"plans.npz")["move"][:,k]
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,j)
    z=[]
    for rep in (t,t+1):
        z.append([[[simulated(s,m,w[0],r,j,u,rep,sub)for u in (np.zeros_like(p),p)]for sub in (2,4)]
                     for w,p in zip(ws,v,strict=True)])
    assert np.isfinite(z).all()
    np.savez(out/"truth.npz",y=z);result(dict(root=r,i=j,calls=24))
def close(out):
    rows=[];drop=[]
    for i,(r,j,k) in enumerate(CASES):
        y=np.concatenate([np.load(dep(f"p{i}_{t}")/"truth.npz")["y"]for t in range(0,66,2)])
        old=np.load(verify(DIR/"zkcontrol"/("run"+tag(r,j)))/"y.npz")["y"]
        q=old[:,:,[0,k]].reshape(3,2,2,2,40).transpose(1,0,2,3,4)
        np.testing.assert_array_equal(y[:2],q)
        v,b=y[:,:,:,1],y[:,:,:,0];ok=joint_contact(v,b);gain=b[...,1]-v[...,1]
        for role,sl in (("start",slice(0,2)),("hold",slice(2,66))):
            count=lambda x:int(x[sl].all((1,2)).sum())
            rows.append(dict(root=r,idx=j,method=ARMS[k],part=role,n=len(y[sl]),
                task=count(ok["task"]),joint=count(ok["joint"]),large=count(ok["joint"]&(gain>.01)),
                over5=int(ok["over5"][sl].any((1,2)).sum()),minimum=gain[sl].min(),mean=gain[sl].mean()))
        for c in [0,1,2,3,4,5,6,*range(16,40)]:
            d=(v-b)[2:,:,:,c]
            drop.append(dict(root=r,idx=j,channel=c,futures=int((d>=-1.e-7 if c<2 else d>1.e-7).any((1,2)).sum()),max_delta=d.max()))
    export(out/"extra.csv",rows);export(out/"loss.csv",drop);result(dict(parents=2,calls=1584))
def plan():
    files=("mx_zkcontrol.py","zk_solve.py","zk_io.py","qx_stats.py")
    jobs={}
    for i,(r,j,k)in enumerate(CASES):
        for t in range(0,66,2):
            jobs[f"p{i}_{t}"]=Task("mx_zkhold.py",(i,t),files=files+(DIR/"zkcontrol"/tag(r,j)/"done.json",DIR/"zkcontrol"/("run"+tag(r,j))/"done.json"))
    jobs["summary"]=Task("mx_zkhold.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:block(int(sys.argv[1]),int(sys.argv[2]),out)
