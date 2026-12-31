"""Convex epigraph for the worst channel within each sampled feedback future.
Keep the existing physical cone and hard nonlinear checks. All quantities here are local directions."""
import numpy as np
from scipy.optimize import nnls
from wa_fields import unit,length
from lh_freedom import all_steps
from zk_solve import core
from zx_joint import uncertainty
from zu_core import active
RESERVE=.16
def shuffle(q,seed=62701):
    # Marginals of the 30 response channels remain identical, only dependence can change.
    ix=np.random.default_rng(seed).random(q.shape[:2]).argsort(0)
    return np.take_along_axis(q,ix[...,None],axis=0)
def geometry(prior):
    mat=np.vstack(prior)
    A=unit(mat[length(mat)>1.e-9])
    g=unit(np.mean(prior,0)[:2])
    d=-.8*(.18*g[0]+.82*g[1])
    return A,d
def retained(ctx,B,C):
    L=C["L"][:,12:]
    A=ctx[-1]["response"]@L
    q=B["G"]@L;u=unit(q)
    valid=active(q,B["prob"])
    direct=C["v"][12:];assert abs(C["v"][:12]).max()<1.e-10
    goal=.18*(.15*u[0]+.85*u[1])-.82*unit(direct)
    mat=[unit(w[active(w)])for w in A]
    mat.append(u[valid]/(1.+.75*uncertainty(B)[valid,None]))
    return np.vstack(mat),-.8*goal
def augment(A,d,q,strength=24.,fee=.45):
    # Coordinates are [v,sqrt(lambda/K) * slack]. The solver accepts H u <= b-.16.
    k=len(q);m=len(A);assert q.shape==(k,30,48)and A.shape[1]==48 and k>=1
    w=np.sqrt(strength/k);D=48+k
    U=np.zeros((m+31*k,D))
    U[:m,:48]=A
    r=U[m:].reshape(k,31,D)
    r[:,:30,:48]=q
    r[:,:,48:]=-np.eye(k)[:,None,:]/w
    norms=length(r)
    rhs=np.zeros(len(U))
    rhs[m:]=RESERVE*(1.-(length(r[:,:,:48])/norms).ravel())
    r/=norms[...,None]
    origin=np.r_[d,np.full(k,-fee*w)]
    return U,rhs,origin,w
def risk(q,v):
    return np.maximum((q@v+RESERVE*length(q)).max(axis=1),0.)
def certificate(H,b,base,z):
    gap=H@z-b+RESERVE
    # Independently fit nonnegative multipliers on the observed active constraints.
    hit=gap>=-1.e-6
    if hit.any():
        y,err=nnls(H[hit].T,base-z,maxiter=10000)
        comp=float(abs(y*gap[hit]).sum())
    else:err=length(base-z);comp=0.
    return float(max(0.,gap.max())),float(err),comp
def raw(A,d,Q,strength=24.,fee=.45,check=False):
    H,b,base,w=augment(A,d,Q,strength,fee)
    n,m=H.shape;assert m<=240 and np.isfinite(H).all()and np.isfinite(base).all()
    M=np.ascontiguousarray(np.pad(H,((0,0),(0,240-m))),dtype="d")
    c=np.ascontiguousarray(np.pad(-base,(0,240-m)),dtype="d")
    t=np.zeros(240);report=np.zeros(4)
    rc=all_steps()(n,M.ctypes.data,b.ctypes.data,c.ctypes.data,RESERVE,1.,1024,t.ctypes.data,report.ctypes.data)
    if rc or report[-1]<=0. or not np.isfinite(t).all():
        return None,dict(valid=0,rc=rc)
    z=t[:m]/report[-1];v=z[:48]
    feasible=float((H@z-b+RESERVE).max())
    err=float(abs(risk(Q,v)-z[48:]/w).max())
    if feasible>1.e-5 or err>3.e-5 or not np.isfinite(z).all():return None,dict(valid=0,rc=8)
    out=dict(valid=1,rc=0,primal=max(0.,feasible),tight=err,iterations=report[1],norm=float(length(v)))
    if check:
        p,f,l=certificate(H,b,base,z)
        out.update(stationarity=f,complementarity=l,relative_comp=l/max(1.,.5*float(length(z-base))**2))
    return v,out
def action(A,d,Q,strength=24.,fee=.45,check=False):
    if strength<=0.:
        v=core(A,np.zeros(len(A)),-d,1.)
        return v,dict(valid=int(bool(v.any())),rc=0)
    v,info=raw(A,d,Q,strength,fee,check)
    if v is None:return core(A,np.zeros(len(A)),-d,1.),info
    assert (A@v).max()<-1.e-7
    return v/abs(v).max(),info
