"""Shift the constraints themselves by a fraction of estimated full-window headroom; no change to external scoring.
The stage can only edit controls starting at u30. Device truth is not part of the function signature."""
import numpy as np
from wn_balance import (models,coefficient,revise,load,single,model,replay_horizon,prefix,
   sw_sample,play,belief,verify_trials,variant,anchored,square_delta,linprog,OptimizeWarning,warnings,
   matrix,WIN)
from zf_retract import local
from zu_core import mapping
from zk_forecast import flags,support
from mx_flow import DIR
REF=WIN+("wq_budget.py",)
SMOOTH=np.r_[0:4,6:18];MOTOR=np.r_[6:18]
RATIO=np.full(30,49./39.);RATIO[[1,3]]=26./21.
def account(a,d,mu,h24,obs,u):
    factor=float(np.clip(h24[-1],-.28,.28))
    update=mu.copy();update[:6]=(1.+h24[:6])/(1.+factor)-1.
    contact=update.copy();contact[6:11]=h24[6:11]
    inferred=update.copy();v=obs["mat"]
    inferred[6:11]=[(v[0]-d["nominal"])*1.e3,np.log(v[1]/900.),(v[2]-10.)/6.,v[3],0.]
    past=support(a,d)
    D=[]
    for k,x in enumerate((mu,update,contact,inferred)):
        w=variant(model(a,d,x,k>=2),factor)
        y=replay_horizon(w)["y"];z=replay_horizon(w,u)["y"]
        delta=flags(z,y,past)[:30].copy()
        delta[SMOOTH]=RATIO[SMOOTH]*square_delta(y[SMOOTH],delta[SMOOTH])
        D.append(delta)
    return np.array(D)
def allowance(ctx,early,share,peaks):
    # Translate the available credit to exact late RMS limits. A predicted increase generates no credit.
    before=np.stack([w["y"][:30]for w in (*ctx[1],ctx[4])])
    bonus=share*np.maximum(-early,0.)
    L=np.broadcast_to(bonus[None],before.shape).copy()if peaks else np.zeros_like(before)
    L[:,SMOOTH]=np.sqrt(before[:,SMOOTH]**2+bonus[None,SMOOTH])-before[:,SMOOTH]
    if not peaks:L[:,[4,5]]=0.
    return L,before
def linear(ctx,first,current,limit,debt):
    p,b,W,lift,net,x=ctx
    vec=[]
    for w in b:vec.append(local(w,current,p[2]))
    Y,J,d=map(np.stack,zip(*vec))
    P=mapping(p[3],x,x["response"][0],"state",5,1.35)[0][12:,12:]
    P=P*(.0014/max(abs(P).sum(1).max(),1.e-9))
    C=matrix()[:,12:]@P
    M=[];rhs=[]
    for j,a in enumerate(b):
        g=J[j,:,12:]@P
        room=limit[j]-d[j,:30]
        M.append(np.pad(g,((0,0),(0,13))))
        rhs.append(.72*room.clip(min=0.))
        ref=a["y"][MOTOR]
        scale=.001*np.maximum(ref**2,.0001)
        X=2.*Y[j,MOTOR,None]*g[MOTOR]/scale[:,None]
        M.append(np.column_stack((X,-np.eye(12),np.zeros(12))))
        rhs.append(-(debt[MOTOR]+square_delta(ref,d[j,MOTOR]))/scale)
    M.append(np.column_stack((np.zeros((12,48)),np.eye(12),-np.ones(12))))
    rhs.append(np.zeros(12))
    for s in (-1.,1.):
        M.append(np.pad(s*C,((0,0),(0,13))))
        rhs.append(np.minimum(.00375-s*current.ravel(),.005-s*(current+first[10:]).ravel()).clip(min=0.))
    A=np.vstack(M);r=np.concatenate(rhs)
    norm=np.linalg.norm(A,axis=1).clip(min=1.e-8)
    objective=np.r_[np.zeros(48),np.ones(12),2.]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        sol=linprog(objective,A/norm[:,None],r/norm,bounds=[(-1.,1.)]*48+[(0.,None)]*13,
                    method="highs",options={"threads":1,"primal_feasibility_tolerance":1.e-8})
    if not sol.success:return current*0.,int(sol.status),0.
    check=max(float(((A@sol.x-r)/norm).max()),float(abs(sol.x[:48]).max()-1.),float(-sol.x[48:].min()),0.)
    assert check<1.e-5
    return (C@sol.x[:48]).reshape(39,6),0,check
def objective(values,debt,base):
    ref=base[:,MOTOR]
    risk=(square_delta(ref[None],values[...,MOTOR])+debt[None,None,MOTOR])/np.maximum(ref[None]**2,.0001)
    m=np.maximum(0.,risk.max(1))
    return m.sum(1)+2.*m.max(1)
def solve(ctx,first,z,debt,share=.5,peaks=False,steps=4):
    limit,b=allowance(ctx,debt,share,peaks)
    current=z.copy();info=np.zeros(6)
    seq=np.array([1.,.76,.55,.38,.24,.15,.09,.05,.025,.01,0.])
    for it in range(steps):
        delta,code,error=linear(ctx,first,current,limit,debt)
        info[0]=max(info[0],code);info[1]=max(info[1],error)
        moves=current[None]+seq[:,None,None]*delta
        assert not moves[:,:5].any()
        cap=(abs(moves+first[None,10:]).max((-2,-1))<=.005001)&(abs(moves).max((-2,-1))<=.003751)
        moves[~cap]=current
        ref=verify_trials(ctx,moves)[:,[0,2,3,1]]
        # Peak and loss use the original nonincrease condition, except explicit peak-credit diagnostic.
        ok=cap&(ref[...,30]<=1.e-7).all(1)&(ref[...,:30]<=limit[None]+1.e-7).all((1,2))
        if not ok[-1]:
            if it==0:return z,np.array([-1.,0.,0.,0.,0.,0.])
            raise ArithmeticError("lost an accepted reference")
        risk=objective(ref,debt,b)
        if it==0:info[2:4]=risk[-1]
        j=int(np.where(ok,risk,np.inf).argmin())
        if risk[j]>=risk[-1]-1.e-10:break
        current=moves[j];info[3]=risk[j];info[4]+=1
        info[5]=int((ref[j,:,:30]>1.e-7).any())
        if risk[j]<1.e-10:break
    return current,info
def context(s,r,i,m,w,n,read,early,coef,u):
    a,d=prefix(s,r,i,m,w);mu=revise(d,single(d,early)[0],coef)
    h,obs=play(s,m,w,r,i,u,prepare=True)
    under=belief(obs,n)[0]
    c,_=anchored(h,obs,n,read)
    return c,account(a,d,mu,under,obs,u)
