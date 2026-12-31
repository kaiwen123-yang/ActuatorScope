"""Offline same candidates. The true paired unedited command is a scoring reference only."""
import os,sys,numpy as np,json
from zm_shadow import *
from mx_flow import Task,result,dep
from pathlib import Path
from qx_stats import export
from mx_zltrial import GRID
ORIGINS=("guard","neural","command")
RULES=("tape","addition","shadow","half","strong")
def lock(r,i,out):
    m=load_control(["fuse"]);w=weigh()[0][0];s=sw_sample(r,i)
    a,d=prep(s,m,w,r,i);W,_=reconstruct(a,d,ensemble("joint"))
    v,h,gap=freeze(W)
    with np.load(verify(DIR/"zltrial"/tag(r,i))/"sealed.npz")as f:old=f["move"][0,[4,3]]
    z=open_action(v,a,d);arm=[*old,z]
    u,delta=zip(*[pair(W if j<2 else v,h,q)for j,q in enumerate(arm)])
    np.savez(out/"decision.npz",move=arm,du=u,ds=delta)
    result(dict(root=r,parent=i,gap=gap))
def act(r,i,out):
    d=dict(np.load(dep(tag(r,i))/"decision.npz"))
    m=load_control(["fuse"]);w=weigh()[0][0];s=sw_sample(r,i)
    table=[];calls=0;gaps=[]
    old=np.load(verify(DIR/"zltrial"/("act"+tag(r,i)))/"actual.npz")["y"]
    for rep in (0,1):
        base=run(s,m,w,r,i,d["du"][0]*0.,d["ds"][0]*0.,rep=rep);calls+=1
        gaps.append(abs(base["y"]-old[0,2*rep,0]).max())
        rows=[];cmd=[];err=[]
        for j in range(3):
            y=[];e=[];mc=[]
            for key,beta in enumerate((None,0.,1.,.5,1.20)):
                u,v=d["du"][j],d["ds"][j]
                if beta is None:
                    q=episode(s,m,w,r,i,z=wrap(d["move"][j]),rep=rep)
                    if j<2:gaps.append(abs(q["y"]-old[0,2*rep,[4,3][j]]).max())
                else:q=run(s,m,w,r,i,u,beta*v,rep=rep)
                calls+=1;y.append(q["y"])
                np.testing.assert_array_equal(q["cmd"][:25],base["cmd"][:25])
                diff=q["cmd"][25:]-base["cmd"][25:]-u
                e.append(np.sqrt((diff*diff).mean())*1e3);mc.append(abs(diff).max())
            rows.extend(y);err.extend(e);cmd.extend(mc)
        table.append(dict(y=np.stack([base["y"],*rows]),err=err,max_cmd=cmd))
    assert max(gaps)<1.e-8
    np.savez(out/"actual.npz",**{k:np.stack([z[k]for z in table])for k in table[0]})
    result(dict(gap=max(gaps),calls=calls))
def grade(out):
    keys=[tag(r,i)for r,i in GRID]
    z=[dict(np.load(dep("a"+k)/"actual.npz"))for k in keys]
    y=np.stack([d["y"]for d in z]);e=np.stack([d["err"]for d in z])
    v=y[:,:,1:];b=y[:,:,:1];q=joint_contact(v,b);g=b[...,1]-v[...,1]
    rows=[]
    for j,l in enumerate(ORIGINS):
        for k,t in enumerate(RULES):
            m=j*len(RULES)+k
            count=lambda f:int(f[:,:,m].all(1).sum())
            rows.append(dict(source=l,mode=t,n=len(y),task=count(q["task"]),joint=count(q["joint"]),
                    large=count(q["joint"]&(g>.01)),over5=int(q["over5"][:,:,m].any(1).sum()),
                    delta_mrad=e[:,:,m].mean(),slide_N=g[:,:,m].mean()))
    export(out/"effects.csv",rows)
    info=[json.loads((dep("a"+k)/"result.json").read_text())for k in keys]
    result(dict(n=len(y),gap=max(a["gap"]for a in info),calls=sum(a["calls"]for a in info)))
def plan():
    tasks={}
    for r,i in GRID:
        k=tag(r,i);f=SHADOW+("qx_stats.py",DIR/"zltrial"/k/"done.json")
        tasks[k]=Task("mx_zmshadow.py",("lock",r,i),files=f)
        tasks["a"+k]=Task("mx_zmshadow.py",("act",r,i),(k,),files=(DIR/"zltrial"/("act"+k)/"done.json",))
    tasks["summary"]=Task("mx_zmshadow.py",("grade",),tuple(tasks))
    return tasks
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="grade":grade(out)
    else:dict(lock=lock,act=act)[op](int(sys.argv[2]),int(sys.argv[3]),out)
