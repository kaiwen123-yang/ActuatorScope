"""Refine an existing feasible command by lowering a predicted motor cost locally.
Constraints, thresholds and reference motion remain fixed. Only estimated replays enter this file."""
from zv_fast import BASIS
from zp_move import DRY,PEAK,sim,wave,feasible,flags
from zl_path import score
from zs_basis import matrix
from zu_core import mapping
from scipy.optimize import linprog,OptimizeWarning
import warnings,numpy as np
def local(w,z,past):
    chunks=[sim(w["v"],z,basis=B)for B in BASIS]
    y=chunks[0]["y"]
    J=np.hstack([v["G"]for v in chunks])[:,:60]
    J[PEAK[y[PEAK]+DRY<past]]=0.
    d=flags(y,w["y"],past)
    return y,J,d
def inspect(ctx,z):
    p,b,W,lift,net,x=ctx
    vals=[local(w,z,p[2])for w in b]
    Y,J,d=map(np.stack,zip(*vals));assert np.all(feasible(d))
    R,_=mapping(p[3],x,x["response"][0],"state",5,1.35)
    # The previous controller may already have used a different direction outside this basis.
    return Y,J,d,R
def lp_step(ctx,z,info,targets,share=.3,authority=.0012):
    p,b,W,lift,net,x=ctx
    Y,J,d,R=info
    assert not z[:5].any()
    L=R[12:,12:]
    # Uniform dimensionless controls, mapped into a pose-aware reduced increment.
    L=L*authority/max(abs(L).sum(1).max(),1.e-9)
    rows=[];rhs=[]
    for k in range(3):
        y=Y[k];A=J[k,:,12:]@L
        # Preserve a prescribed fraction of each favorable model margin.
        limit=share*np.maximum(0.,-d[k,:30])
        limit[:2]=min(share,.3)*np.maximum(0.,-d[k,:2])
        for h,r in enumerate(A):
            if np.linalg.norm(r)<1.e-12:continue
            q=np.r_[r,0.]
            bound=limit[h]
            if h in targets:
                q[-1]=max(.001,y[h])
                bound=0.
            rows.append(q);rhs.append(bound)
    # Enforce the original authority bound in reference coordinates.
    C=matrix()[:,12:]@L
    for sign in (-1.,1.):
        rows.extend(np.column_stack([sign*C,np.zeros(len(C))]))
        rhs.extend(.00375-sign*z.ravel())
    D=np.stack(rows);b0=np.asarray(rhs)
    scale=np.linalg.norm(D[:,:-1],axis=1).clip(1.e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        # Last coordinate represents a relative drop of one part per thousand.
        D[:,-1]*=.001
        sol=linprog(np.r_[np.zeros(48),-1.],D/scale[:,None],b0/scale,bounds=[(-1.,1.)]*48+[(0.,None)],
            method="highs",options={"threads":1,"primal_feasibility_tolerance":1.e-8})
    if not sol.success:return np.zeros_like(z),0.,int(sol.status)
    diff=(C@sol.x[:-1]).reshape(39,6)
    assert not diff[:5].any()and abs(z+diff).max()<.003751
    return diff,float(sol.x[-1]),0
def verify_trials(ctx,trial):
    p,b,_,lift,net,x=ctx
    raw=[sim(b[0]["v"],z,log=True)for z in trial]
    a,c=score(lift,b[0],p[2],(trial,np.stack([a["y"]for a in raw]),
         np.stack([wave(a["h"],b[0]["v"]["args"][4])for a in raw])))
    rows=[a,c]
    for w in b[1:]:rows.append(flags(np.stack([sim(w["v"],z)["y"]for z in trial]),w["y"],p[2]))
    return np.stack(rows,1)
def repair(ctx,z,info,targets,share):
    diff,value,status=lp_step(ctx,z,info,targets,share)
    u=z+diff*np.array([1.,.8,.6,.45,.32,.23,.16,.11,.075,.05,.033,.02,.01,0.])[:,None,None]
    q=verify_trials(ctx,u)
    ok=feasible(q.max(1))
    # The initial motion is the fallback and has already passed the same four nonlinear screens.
    assert ok[-1]
    rel=q[:,:,targets]/np.maximum(.001,ctx[-1]["base"][[0,3,1,2]][:,targets])[None]
    advantage=np.min(rel[-1:]-rel,axis=(1,2))
    # Avoid accepting an apparent reduction at the expense of the task improvement.
    worst=-q[:,:,1].max(1)
    allowed=ok&(worst>=.60*worst[-1])
    index=int(np.where(allowed,advantage,-np.inf).argmax())
    return u[index],dict(status=status,promised=value,predicted=float(advantage[index]),scale=int(index),
          move=float(abs(u[index]-z).max()),remaining=float(worst[index]))
