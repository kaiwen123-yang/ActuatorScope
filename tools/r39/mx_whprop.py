"""Propagate common sensor perturbations through estimated physics and differentiated feedback.
Deployment bank has no access to subject/drift IDs or measured futures. Aligned supervision is stored separately."""
from wa_fields import SOURCES,GROUP,EPS,DIR,verify,parts,actual
from mx_wameasure import token,draw,source,BLOCKS
from zs_basis import person,prep_code,keys,sw_sample,plant,collect,record,load_control,weigh,ensemble,full
from zv_fast import BASIS,section,unpack
from zk_forecast import noise
from mx_flow import Task,result,dep
from qx_stats import export
from jx_episode import NOISE
import os,json,sys
from pathlib import Path
import numpy as np
N=6
DRAWS=12
DATA=SOURCES+("mx_whprop.py","zv_fast.py","zk_forecast.py","zs_basis.py","dx_duet.py","dx_temporal.py","jx_episode.py",
               DIR/"wameasure/summary/done.json")
def design():
    g=np.random.default_rng(63101)
    v=g.normal(size=(DRAWS//2,39,12))*NOISE
    return np.concatenate([v,-v])
def jacobian(base,h,past,e):
    w=noise(base,e)
    out=unpack([section(w,b,False)for b in BASIS],w,False)
    return full(h,past,out["y"],out["G"])[1]
def series(base,h,past,patterns):
    return np.stack([jacobian(base,h,past,e)for e in patterns])
def public_sim(ctx):
    # Only the controller's predicted physical model, arrived history, past maxima and constant design draws.
    return series(ctx[0][0],ctx[-1]["h"],ctx[0][2],design())
def paired(r,i,k):
    e=np.stack([draw(r,i,j)for j in range(2*BLOCKS[k])])
    if k=="fit":
        z=np.random.default_rng([r,i,976]).normal(size=(65,12))*NOISE
        e=np.vstack((z[None,25:64],e))
    return e
def pair_context(r,i,tap,m,w,n):
    sys0=sw_sample(r,i);arm=[]
    for z in keys(i):
        a,d=collect(sys0,m,w,r,z,tap)
        packet=record(a,d,n)
        context=packet[1]
        h=np.column_stack([context["ports"].reshape(25,-1),context["past"]])
        arm.append((packet[0],h,packet[2],d["cmd"]))
    plant.robot.cache_clear()
    return arm
def work(k,j,out):
    r=GROUP[k][0];m=load_control(["fuse"]);w=weigh()[0][0];n=ensemble("joint")
    forecast=[];teaching=[];checks=[]
    for v in range(j,j+N):
        i=person(k,v);tap=prep_code(k,v);ctx=pair_context(r,i,tap,m,w,n)
        with np.load(verify(DIR/"zsdata"/("p"+source(k,v)))/"legal.npz")as x:
            visible=x["h"][v%2];cmd=x["cmd"][v%2];y=x["response"][v%2]
        a=[];b=[]
        for h,(p,hist,prior,original)in enumerate(ctx):
            np.testing.assert_array_equal(original,cmd[h])
            np.testing.assert_array_equal(hist,visible[h])
            nominal=jacobian(p,hist,prior,np.zeros((39,12)))
            checks.append(float(np.max(abs(nominal-y[h,0]))))
            a.append(series(p,hist,prior,design()))
            b.append(series(p,hist,prior,paired(r,i,k)))
        forecast.append(a);teaching.append(b)
    assert max(checks)<1.e-7 and np.isfinite(forecast).all()and np.isfinite(teaching).all()
    np.savez(out/"design.npz",G=np.array(forecast))
    np.savez(out/"supervise.npz",G=np.array(teaching))
    result(dict(split=k,first=j,n=N,diagnostic=2*N*len(teaching[0][0]),virtual=2*N*DRAWS,checks=len(checks),gap=max(checks)))
def nodes(k):return [k+str(j)for j in range(0,GROUP[k][1],N)]
def close(out):
    rows=[]
    for k,(r,n)in GROUP.items():
        p=[json.loads((dep(t)/"result.json").read_text())for t in nodes(k)]
        assert sum(v["n"]for v in p)==n
        rows.append(dict(k=k,n=n,**{j:sum(v[j]for v in p)for j in ("virtual","diagnostic","checks")},gap=max(v["gap"]for v in p)))
    export(out/"inputs.csv",rows)
    result(dict(n=sum(t["n"]for t in rows),virtual=sum(t["virtual"]for t in rows),
         paired=sum(t["diagnostic"]for t in rows),maxerr=max(t["gap"]for t in rows)))
def plan():
    jobs={}
    for k,(r,n)in GROUP.items():
        assert not n%N
        for j in range(0,n,N):
            files=tuple(DIR/"zsdata"/("p"+source(k,v))/"done.json"for v in range(j,j+N,2))
            jobs[k+str(j)]=Task("mx_whprop.py",(k,j),files=DATA+files)
    jobs["summary"]=Task("mx_whprop.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(sys.argv[1],int(sys.argv[2]),out)
