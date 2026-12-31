"""Two selected QY parents only. Hold each policy fixed before substituting future noise."""
import sys,os,json
from pathlib import Path
import numpy as np
from zk_solve import (nominal,prep,designs,derive,direction,screen,support,spline,simulated,
                      sw_sample,plant,load_control,weigh,ensemble,SOLVE,joint_contact)
from mx_qymenu import name
from mx_flow import verify,Task,DIR,result,dep
from qx_stats import export
ROOT=4070052
PAIRS=((59,4),(52,11))
def prepare(i,k,out):
    s=sw_sample(ROOT,i);m=load_control(["fuse"]);nets=ensemble("joint")
    moves=[];g=[]
    for row in weigh():
        a,d=prep(s,m,row[0],ROOT,i)
        v=designs(a,d,m,nets)[2 if k==4 else 1]
        ctx=[derive(v,spline())];past=support(a,d)
        params={}if k==4 else dict(axis=.45,width=5.)
        q=direction(ctx,past,a.geom,a.ref["qr"][25:],**params)
        z,x,_,_=screen(ctx,q,past)
        moves.append(z);g.append(x)
    tag=name(ROOT,2*(i//2))
    with np.load(verify(DIR/"zkcone2"/tag)/"legal.npz")as t:
        gap=abs(t["z"][i%2,k]-moves[0]).max()
        assert gap<1.e-10
    np.savez(out/"moves.npz",z=moves)
    result(dict(parent=i,recipe=k,gap=gap,gain=g))
def execute(i,first,out):
    s=sw_sample(ROOT,i);m=load_control(["fuse"]);ws=weigh()
    v=np.load(dep("pre"+str(i))/"moves.npz")["z"]
    d=[]
    for j in range(first,min(first+2,34)):
        d.append([[[simulated(s,m,w[0],ROOT,i,u,j,sub)for u in (np.zeros_like(z),z)]
                    for sub in (2,4)] for w,z in zip(ws,v,strict=True)])
    np.savez(out/"eval.npz",y=d)
    result(dict(parent=i,first=first,calls=len(d)*12))
def run(out):
    rows=[]
    for i,k in PAIRS:
        a=np.concatenate([np.load(dep(f"p{i}_{j}")/"eval.npz")["y"]for j in range(0,34,2)])
        assert a.shape==(34,3,2,2,40)
        b=a[:,:,:,0];v=a[:,:,:,1];q=joint_contact(v,b);gain=b[...,1]-v[...,1]
        for group,idx in [("old",slice(2)),("rep",slice(2,34))]:
            used=lambda z:z[idx].all((1,2))
            rows.append(dict(parent=i,mode=("correct"if k==4 else "broad"),group=group,n=len(a[idx]),
                task=int(used(q["task"]).sum()),joint=int(used(q["joint"]).sum()),
                large=int(used(q["joint"]&(gain>.01)).sum()),min_gain_N=gain[idx].min(),
                over5=int(q["over5"][idx].any((1,2)).sum()),max_axis_count=int(((v-b)[idx,...,16:]>1.e-7).any((1,2)).sum(1).max())))
        assert (q["joint"][:2,0,0]&(gain[:2,0,0]>.01)).all()
    export(out/"witness.csv",rows);result(dict(parents=2,calls=816,draws=34))
def plan():
    jobs={}
    for i,k in PAIRS:
        t="pre"+str(i)
        jobs[t]=Task("mx_zkwitness.py",("prepare",i,k),files=SOLVE+("mx_qymenu.py","qx_stats.py",
                    DIR/"zkconesum/results/done.json",DIR/"zkcone2"/name(ROOT,2*(i//2))/"done.json"))
        for j in range(0,34,2):jobs[f"p{i}_{j}"]=Task("mx_zkwitness.py",("execute",i,j),(t,))
    jobs["summary"]=Task("mx_zkwitness.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":run(out)
    else:dict(prepare=prepare,execute=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
