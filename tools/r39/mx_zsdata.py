"""Sign precommitted axes, then measure each one against the actual feedback simulator."""
from zs_basis import (GROUP,FILES,EPS,prepare,teacher,person,models,load_control,weigh,ensemble,
                      changes,packseq,DIR,verify,np)
from mx_flow import Task,result,dep
from pathlib import Path
import os,sys,json
N=2
def batches(k):return [k+str(j)for j in range(0,GROUP[k][1],N)]
def pre(k,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("joint");reader=models("tangent")
    z=packseq([prepare(k,t,m,w,nets,reader)for t in range(j,j+N)])
    assert z["response"].shape==(N,2,4,30,60)
    assert all(np.isfinite(v).all()for v in z.values())
    np.savez(out/"legal.npz",**z,grid=changes())
    result(dict(split=k,first=j,n=N,eps=EPS))
def run(k,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0]
    with np.load(dep("p"+k+str(j))/"legal.npz")as f:
        cmd=f["cmd"];axes=f["grid"]
    z=packseq([teacher(k,t,m,w,cmd[t-j],axes)for t in range(j,j+N)])
    assert z["y"].shape==(N,2,2,121,40) and all(np.isfinite(v).all()for v in z.values())
    np.savez(out/"teacher.npz",**z)
    result(dict(split=k,n=N,parents=z["parent"].tolist(),pulses=int((z["tap"]>0).sum()),calls=484*N))
def close():
    info={}
    for k,(r,n)in GROUP.items():
        data=[json.loads((dep(v)/"result.json").read_text())for v in batches(k)]
        p=sum([v["parents"]for v in data],[]);assert p==[person(k,i)for i in range(n)]
        info[k]=dict(root=r,n=n,drivers=np.bincount(np.array(p)%4,minlength=4).tolist(),
                     pulses=sum(v["pulses"]for v in data),calls=sum(v["calls"]for v in data))
    result(info)
def plan():
    jobs={}
    for k,(r,n)in GROUP.items():
        for j in range(0,n,N):
            tag=k+str(j)
            jobs["p"+tag]=Task("mx_zsdata.py",("pre",k,j),files=FILES)
            jobs[tag]=Task("mx_zsdata.py",("run",k,j),("p"+tag,))
    jobs["summary"]=Task("mx_zsdata.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    task=sys.argv[1]
    if task=="close":close()
    else:dict(pre=pre,run=run)[task](sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
