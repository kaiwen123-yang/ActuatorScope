"""Learned subspace plus unmeasured orthogonal complement from the electromechanical prior."""
import numpy as np
from functools import lru_cache
from zs_basis import matrix,full,PEAK
from mx_ztpeaks import peaks
from zx_joint import (Bforecast,Cforecast,cdata,checked,proposal,uncertainty,FILES)
from zu_search import problem,eval_step,solve,unit
from zu_core import active,core,norm
from of_policy import basis as pose_basis
from zp_move import DRY,scale_for
from zk_solve import transform
EXP=FILES+("ze_expand.py","mx_ztpeaks.py")
@lru_cache(None)
def factors():
    U=matrix()
    V=np.linalg.solve(U.T@U,U.T)
    P=U@V;R=np.eye(234)-P
    assert np.linalg.matrix_rank(U)==60 and abs(P-P.T).max()<1.e-10
    assert abs(V@U-np.eye(60)).max()<1.e-10 and abs(P@R).max()<1.e-10
    assert not P[:30,30:].any()and not P[30:,:30].any()
    return U,V,P,R
def anchored(a,d,n,reader):
    ctx=problem(a,d,n,reader)
    p,b,W,lift,prior,x=ctx
    pk,J,frame,_=peaks(p[0])
    U=factors()[0]
    x["W"]=(W.reshape(-1,234)@U).reshape(39,49,60)
    x["W"][:,30:43]=J
    x["integrated"]=x["ref"].copy()
    x["integrated"][:,30:43]=pk;x["pkgrad"]=J
    assert abs(frame-x["ref"][:,30:43]).max()<1.e-8
    A=np.stack([full(x["h"],x["past"],g["y"],g["G"])[1]for g in b+[prior]])
    assert abs(A@U-x["response"]).max()<1.e-8
    return ctx,A
def expand(prior,G,weight=1.):
    U,V,P,R=factors()
    return prior+np.asarray(weight)*(G-prior@U)@V
def operator(ctx,A,use="adaptive",ratio=.60,delay=5):
    p,b,W,lift,prior,x=ctx
    q=x["q"];s=x["scale"];s=s.max()*(s/s.max())**.45
    N,T,_=pose_basis(p[3],q,s)
    if use=="adaptive":
        a=A[0].reshape(30,39,6)*s
        a=a/np.maximum(1.e-10,np.linalg.norm(a,axis=(1,2),keepdims=True))
        e=lambda M:(np.einsum("atj,tjk->atk",a,M)**2).mean(-1)
        n=e(N);t=e(T)
        balance=((t[6:].mean(0)+.0002)/(n[6:].mean(0)+.0002))**.30
        assist=((n[:2].mean(0)+.001)/(t[:2].mean(0)+.001))**.12
        w=np.clip(balance*assist,.55,2.1)
    else:w=np.full(39,dict(equal=1.,posture=2.5,path=.30,no_pose=0.)[use])
    M=np.maximum(0.,1.-abs(np.subtract.outer(np.arange(39),np.arange(39)))/8.)
    M/=M.sum(1,keepdims=True);M[:delay]=0.
    basis=s[:,None]*(T+w[:,None,None]*N)
    Z=np.einsum("tij,tk->tikj",basis,M).reshape(234,234)
    U,V,P,R=factors()
    K=(P+ratio*R)@Z
    assert not K[:6*delay].any()
    return K,w
def propose(ctx,A,B,C,ratio=.60,config="adaptive",layer="full",preference=.55,delay=5):
    K,balance=operator(ctx,A,config,ratio,delay)
    U,V,P,R=factors()
    prior=A[0];G=B["G"]
    estimate=expand(prior,G)
    assert abs(estimate@U-G).max()<1.e-7 and abs((estimate-prior)@R).max()<1.e-7
    relative=uncertainty(B)
    if layer=="calibrated":estimate=expand(prior,G,(1.-relative)[:,None])
    elif layer=="missing":estimate=G@V
    elif layer=="tangent":estimate=expand(A[3],G)
    gradient_set=list(A)+([]if layer=="prior"else [estimate])
    goals=[];rows=[]
    for j,a in enumerate(gradient_set):
        q=a@K;enable=active(q,B["prob"]if j==4 else None)
        if not enable[:4].all():return np.zeros((39,6))
        h=unit(q);goals.append(.12*h[0]+.88*h[1])
        if j==4:h=h/(1.+.75*relative[:,None])
        rows.append(h[enable])
    H=np.concatenate(rows)
    goal=unit(np.mean(goals,0))
    wish=unit(K.T@(U@C["coeff"]))
    goal=(1.-preference)*goal-preference*wish
    v=core(H,np.zeros(len(H)),goal,.55)
    if not v.any()or (H@v).max()>=-1.e-10:return np.zeros((39,6))
    u=(K@v).reshape(39,6)
    assert not u[:delay].any()
    return u/max(1.,abs(u).max()/.00125)
def candidates(ctx,A,B,C):
    v=B["coupled"];p=C["joint"]
    choices={
       "expand":("coupled","joint",{}),
       "early":("coupled","joint",dict(delay=0)),
       "transfer":("transfer","joint",{}),
       "span":("coupled","joint",dict(ratio=0.)),
       "unscaled":("coupled","joint",dict(ratio=1.)),
       "equal":("coupled","joint",dict(config="equal")),
       "prior":("coupled","joint",dict(layer="prior")),
       "missing":("coupled","joint",dict(layer="missing")),
       "confidence":("coupled","joint",dict(layer="calibrated")),
       "tangent":("coupled","joint",dict(layer="tangent")),
       "without_goal":("coupled","joint",dict(preference=0.)),
       "winner":("winner","joint",{}),
       "nocross_B":("nocross","joint",{}),
       "nocross_C":("coupled","nocross",{}),
       "nocross":("nocross","nocross",{}),
       "gru":("recurrent","recurrent",{}),
       "noresponse":("noresponse","joint",{}),
       "nodecision":("coupled","forecast",{})}
    act={"wide":solve(ctx,{"G":A[0]},mode="wide")["z"],
        "reduced":checked(ctx,proposal(ctx,v,p,"strict"),v)}
    for tag,(b,c,params)in choices.items():
        u=propose(ctx,A,B[b],C[c],**params)
        act[tag]=checked(ctx,u,B[b])
        if tag=="expand":act["shrink"]=checked(ctx,u,B[b],"shrink")
    dr=[abs(a[:5]).max()for name,a in act.items()if name!="early"];assert not max(dr)
    return act
