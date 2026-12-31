"""Paired per-parent quality summaries. The parent preserves all perturbations and both futures."""
from mx_ztfit import *
from qx_stats import export
from mx_flow import verify
import json
SETS={"force":np.arange(2),"position":np.arange(2,4),"Irms":np.arange(6,12),"Trms":np.arange(12,18),
       "Ipeak":np.arange(18,24),"Tpeak":np.arange(24,30),"Fpeak":np.array([4]),"weak":np.array([6,12,18,24])}
QF=FIT+("zt_quality.py","qx_stats.py")
def natural(x,idx=0):
    z=x["corrected"]if idx==3 else x["integrated"]
    h=clocks(z,x["base"][:,:,idx,:][...,PEAK])+1
    return dict(z=z,G=x["response"][:,:,idx],prob=np.eye(40)[h])
def mean_axes(v):return v.reshape(len(v),-1).mean(-1)
def dist(a,b):
    # A spurious prediction in an inactive row and a missing active row both incur unit loss.
    p=np.linalg.norm(a,axis=-1);q=np.linalg.norm(b,axis=-1)
    return np.linalg.norm(a-b,axis=-1)/np.maximum(p+q,1.e-8)
def metrics(t,p):
    a=p["G"].astype(float)[:,:,None];b=t["G"]
    out={};rows=[]
    for name,id in SETS.items():
        f=a[...,id,:];g=b[...,id,:]
        cos,active,truth=alignment(f,g);both=active&truth
        out[name]=mean_axes(dist(f,g))
        out[name+"_delay"]=mean_axes(dist(f[...,12:],g[...,12:]))
        out[name+"_cross"]=mean_axes(dist(f[:,1]-f[:,0],g[:,1]-g[:,0]))
        rows.append(dict(channel=name,count=int(truth.size),affected=int(truth.sum()),miss=int((truth&~active).sum()),
             false=int((~truth&active).sum()),both=int(both.sum()),negative=int(((cos<0.)&both).sum()),
             cosine=float(np.median(cos[both]))if both.any()else ""))
    lab=clocks(t["hold"],t["level"][...,PEAK])+1
    B=np.eye(40)[lab];P=p["prob"][:,:,None]
    assert abs(P.sum(-1)-1.).max()<1.e-5
    out["peak_Brier"]=mean_axes(((P-B)**2).sum(-1))
    out["peak_hit"]=mean_axes(P.argmax(-1)==lab)
    out["peak_past_Brier"]=mean_axes((P[...,0]-B[...,0])**2)
    for j,k in ((1,"I1"),(7,"T1"),(0,"pressure")):
        out[k+"_time"]=mean_axes(P[...,j,:].argmax(-1)==lab[...,j])
        out[k+"_past"]=mean_axes((P[...,j,0]-B[...,j,0])**2)
    for key,col in (("force_N",0),("I_A",slice(3,9)),("T_Nm",slice(9,15)),("U_rad",slice(43,49))):
        e=p["z"][:,:,None,...,col]-t["hold"][...,col]
        out[key]=np.sqrt(mean_axes(e*e))
    return out,rows
def evaluate(split,methods,lab):
    allrows=[];status=[];pairs=[];by={}
    n=len(lab["G"]);rng=np.random.default_rng(52109)
    for group,keep in (("all",np.arange(n)),("new",np.flatnonzero(np.arange(n)%4>1)),
                       ("known",np.flatnonzero(np.arange(n)%4<2))):
        if split!="dev"and group!="all":continue
        t={k:v[keep]for k,v in lab.items()if k in ("hold","level","G")}
        for k,v in methods.items():
            z,r=metrics(t,{q:a[keep]for q,a in v.items()if q in ("z","G","prob")})
            assert all(np.isfinite(a).all()for a in z.values())
            by[k]=z
            allrows.append(dict(split=split,group=group,method=k,n=len(keep),**{q:float(a.mean())for q,a in z.items()}))
            for a in r:status.append(dict(split=split,group=group,method=k,n=len(keep),**a))
        if "coupled"not in by:continue
        w=rng.multinomial(len(keep),np.full(len(keep),1./len(keep)),size=10000)/len(keep)
        for other in by:
            if other=="coupled":continue
            keys=list(by[other]);a=np.column_stack([by["coupled"][f]-by[other][f]for f in keys])
            lo,hi=np.quantile(w@a,[.025,.975],axis=0)
            for i,f in enumerate(keys):
                pairs.append(dict(split=split,group=group,ref=other,metric=f,n=len(keep),
                    delta=a[:,i].mean(),low=lo[i],high=hi[i]))
    return allrows,status,pairs
