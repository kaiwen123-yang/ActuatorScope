"""Carry the counterfactual full-window effort of the first amendment into the next.
The early and late simulation starts differ; carry squared rather than raw RMS changes."""
from wm_joint import (FILES,coefficient,revise,load,models,single,model,replay_horizon,prefix,
                     sw_sample,play,np,packseq,belief,verify_trials,feasible)
from mx_wmtrial import OPTIONS,ROOTS,GRID,F,tag
from wg_world import variant
from ze_expand import anchored
from zf_retract import inspect,matrix
from scipy.optimize import linprog,OptimizeWarning
import warnings
from mx_flow import DIR,verify
WIN=tuple(dict.fromkeys(F+("wn_balance.py","wg_world.py","zf_retract.py","ze_expand.py",
            DIR/"wmtrial/summary/done.json")))
MOTOR=slice(6,18)
ROWS=("original","inferred","contact","measured")
def square_delta(b,delta):
    # A pair shares both state and trajectory before intervention. 2*b*d+d^2 is the squared-RMS change.
    return 2.*b*delta+delta*delta
def estimate(a,d,mu,latest,current,u):
    # Simulate both prospective paths from the same early anchor. Revisions use only packets <=24.
    prior=mu.copy()
    factor=float(np.clip(latest[-1],-.28,.28))
    updated=mu.copy();updated[:6]=((1.+latest[:6])/(1.+factor))-1.
    combined=updated.copy();combined[6:11]=latest[6:11]
    empirical=updated.copy();v=current["mat"]
    empirical[6:11]=[(v[0]-d["nominal"])*1000.,np.log(v[1]/900.),(v[2]-10.)/6.,v[3],0.]
    changes=[];force=[]
    for k,x in enumerate((prior,updated,combined,empirical)):
        scene=variant(model(a,d,x,k>=2),factor)
        hold=replay_horizon(scene)["y"];alter=replay_horizon(scene,u)["y"]
        changes.append((49./39.)*square_delta(hold[MOTOR],(alter-hold)[MOTOR]))
        force.append(hold[1]-alter[1])
    return np.stack(changes),np.asarray(force)
def late0(ctx):
    return np.stack([w["y"][MOTOR]for w in (ctx[1][0],ctx[4],ctx[1][1],ctx[1][2])])
def combined_cost(ctx,values,balance):
    reference=late0(ctx)
    x=square_delta(reference[None],values[...,MOTOR])+balance[None,None]
    return np.maximum(x/np.maximum(reference[None]**2,.0001),0.).max(1)
def project(ctx,z,first,balance):
    Y,J,d,R=inspect(ctx,z)
    L=R[12:,12:];L=L*(.0012/max(abs(L).sum(1).max(),1.e-9))
    C=matrix()[:,12:]@L
    rows=[];rhs=[]
    # 48 shape coefficients, one nonnegative slack per load in parts per thousand, and their maximum.
    for i,w in enumerate(ctx[1]):
        H=J[i,:,12:]@L
        cap=.60*np.maximum(0.,-d[i,:30]);cap[:2]=.3*np.maximum(0.,-d[i,:2])
        rows.append(np.pad(H,((0,0),(0,13))));rhs.append(cap)
        ref=w["y"][MOTOR]
        diff=Y[i,MOTOR]-ref
        scale=.001*np.maximum(ref*ref,.0001)
        local=2.*Y[i,MOTOR,None]*H[MOTOR]/scale[:,None]
        rows.append(np.column_stack((local,-np.eye(12),np.zeros(12))))
        rhs.append(-(balance+square_delta(ref,diff))/scale)
    rows.append(np.column_stack((np.zeros((12,48)),np.eye(12),-np.ones(12))))
    rhs.append(np.zeros(12))
    for s in (-1.,1.):
        rows.append(np.pad(s*C,((0,0),(0,13))))
        b=np.minimum(.00375-s*z.ravel(),.005-s*(first[10:]+z).ravel())
        rhs.append(b.clip(min=0.))
    A=np.vstack(rows);b=np.concatenate(rhs)
    ok=np.linalg.norm(A,axis=1)>1.e-12
    weight=np.linalg.norm(A[ok],axis=1)
    M=A[ok]/weight[:,None];q=b[ok]/weight
    objective=np.r_[np.zeros(48),np.ones(12),2.]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        sol=linprog(objective,M,q,bounds=[(-1.,1.)]*48+[(0.,None)]*13,
             method="highs",options={"threads":1,"primal_feasibility_tolerance":1.e-8})
    if not sol.success:return z*0.,int(sol.status),0.
    gap=max(float((M@sol.x-q).max()),float(np.max(abs(sol.x[:48]))-1.),float(-sol.x[48:].min()),0.)
    assert gap<1.e-5
    u=(C@sol.x[:48]).reshape(39,6)
    assert not u[:5].any()
    return u,0,gap
def refine(ctx,first,start,balance,iters=3):
    z=start.copy()
    report=[0,0.,0.,0.,0.]
    if not start.any()or not np.any(balance>1.e-12):return z,np.asarray(report)
    rates=np.array([1.,.72,.50,.32,.20,.12,.06,.03,.01,0.])
    if not feasible(verify_trials(ctx,z[None]).max(1))[0]:
        return z,np.array([-1.,0.,0.,0.,0.])
    for j in range(iters):
        v,code,gap=project(ctx,z,first,balance)
        report[0]=code;report[1]=max(report[1],gap)
        trial=z[None]+rates[:,None,None]*v
        valid=(abs(trial+first[None,10:]).max((-1,-2))<=.005001)&(abs(trial).max((-1,-2))<=.003751)
        trial[~valid]=z
        q=verify_trials(ctx,trial)
        risk=combined_cost(ctx,q,balance)
        value=risk.sum(-1)+2.*risk.max(-1)
        if not j:
            report[2]=report[3]=value[-1];minforce=-.55*q[-1,:,1].max()
        gain=-q[:,:,1].max(-1)
        allowed=feasible(q.max(1))&(gain>=minforce)&valid
        assert allowed[-1]
        k=np.where(allowed,value,np.inf).argmin()
        if value[k]+1.e-10>=value[-1]:break
        z=trial[k];report[3]=value[k];report[4]+=1
        if value[k]<=1.e-10:break
    assert abs(z+first[10:]).max()<=.005001 and not z[:5].any()
    return z,np.asarray(report)
def amendments(s,r,i,m,w,n,read,early,coeff,u,z):
    if not u.any():return None
    a,d=prefix(s,r,i,m,w)
    mu=revise(d,single(d,early)[0],coeff)
    h,d1=play(s,m,w,r,i,u,prepare=True)
    update=belief(d1,n)[0]
    ctx,_=anchored(h,d1,n,read)
    excess,gain=estimate(a,d,mu,update,d1,u)
    return ctx,excess,gain,d1["cmd"]
