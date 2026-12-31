"""Use estimated row directions to propose trajectories. All proposals undergo the same nonlinear check."""
import numpy as np
from zu_core import program,matrix,unit
from zp_move import (sim,wave,DRY,RATIOS,flags,feasible,learned,record,linearize,worlds,derive,
                     spline,models,ensemble,load_control,weigh,sw_sample,plant,collect,episode,wrap)
from zl_path import score
from zk_solve import direction
from zs_basis import indicators
from zt_quality import QF
UF=QF+("zu_core.py","zu_search.py")
def problem(a,d,nets,reader):
    p=record(a,d,nets)
    v,ctx,*_=p;raw,W=linearize(v)
    b=[raw]+[derive(w,spline())for w in worlds(v)[1:]]
    lift,net,_=learned(v,ctx,b[0],W,reader)
    x=indicators(p,b,W,lift,net)
    return p,b,W,lift,net,x
def eval_step(b,lift,past,u,ratios=RATIOS):
    if abs(u).max()<1.e-11:return u*0.,0.,0.,0
    z=u[None]*np.asarray(ratios)[:,None,None]
    assert np.max(abs(z))<=.005001
    main=[sim(b[0]["v"],v,log=True)for v in z]
    t=np.stack([wave(v["h"],b[0]["v"]["args"][4])for v in main])
    raw=np.stack([a["y"]for a in main])
    ph,nn=score(lift,b[0],past,(z,raw,t))
    q=np.maximum(ph,nn)
    for m in b[1:]:
        idx=np.flatnonzero(feasible(q))
        if len(idx):
            y=np.stack([sim(m["v"],z[j])["y"]for j in idx])
            q[idx]=np.maximum(q[idx],flags(y,m["y"],past))
    ok=feasible(q)
    best=int(np.where(ok,-q[:,1],0.).argmax())
    if not ok.any():return u*0.,0.,0.,0
    return z[best],float(-q[best,1]),ratios[best],int(ok.sum())
def solve(ctx,y,kind="state",duration=5,mode="pair",beta=.5,weak=1.,width=1.6,bias=.42):
    p,b,W,lift,net,x=ctx
    v,features,past,geo,qr,offset=p
    if mode=="wide":
        window=np.ones(39);window[:duration]=0.
        u=direction(b+[net],past,geo,qr,width=8.,axis=.45,window=window)
        h=0.;c=np.zeros(60);q=np.ones(10)
    else:
        u,c,q,h=program(x,geo,y["G"],y.get("prob"),kind,duration,mode,beta,weak,width,bias)
    assert not u[:duration].any()
    z,val,frac,num=eval_step(b,lift,past,u)
    return dict(z=z,coeff=c*frac,ray=c,ratio=q,forecast=val,factor=frac,count=num,margin=h,nonzero=int(abs(u).max()>1.e-10))
def options():
    return {"wide":("coupled",dict(mode="wide")),
        "physical":("coupled",dict(mode="physical",kind="equal")),
        "legacy":("coupled",dict(mode="legacy",kind="equal")),
        "model":("coupled",dict(mode="model")),
        "pair":("coupled",{}),
        "equal":("coupled",dict(kind="equal")),
        "posture":("coupled",dict(kind="posture")),
        "path":("coupled",dict(kind="path")),
        "no_pose":("coupled",dict(kind="no_pose")),
        "weak":("coupled",dict(weak=2.5)),
        "tube":("coupled",dict(mode="tube",beta=.35)),
        "tube2":("coupled",dict(mode="tube",beta=.70)),
        "blend":("coupled",dict(mode="mixed")),
        "peaks":("coupled",dict(mode="peaks")),
        "wider":("coupled",dict(width=2.5)),
        "early":("coupled",dict(duration=0)),
        **{k:(k,{})for k in ("recurrent","timing","winner","nocross","noresponse","frame")}}
