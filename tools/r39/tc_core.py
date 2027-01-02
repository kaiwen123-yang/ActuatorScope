"""Closed-loop first segment in the synchronized coordinates. Input is a sealed causal bank only."""
from yh_policy import risks,coordinates,hard,action,mapping
from yc_solve import T,backtrack,envs,recheck
from zk_forecast import sim,flags
from wt_center import detached,project
import numpy as np
KIND=("coarse","tiny","cut","partial","cut16","scale15","scale0","scale16","smooth","match15","match0",
      "same15","same0","safe_cut","safe_partial")
def amplitude(a):return np.max(abs(T@a))
def solve(x,geo,reduction,tail=1.,width=1.):
    H=x["joint_G"].astype(float)
    R,ratio=mapping(geo,x,np.pad(H,((0,0),(12,0))),kind="state",width=width)
    R=R[12:,12:].copy()
    R[::6]*=reduction;R[5::6]*=tail
    Q=risks(x,R,"coarse")
    R,gap,cond=coordinates(R,Q,3.)
    Q=risks(x,R,"coarse");A,d=hard(x,H,R,"coarse")
    w,c=action(A,d,Q,48.)
    ok=bool(w.any()and (A@w).max()<-1.e-10)
    v=R@w if ok else np.zeros(48)
    if reduction==0.:assert np.count_nonzero(v[::6])==0
    return v/max(amplitude(v),1.e-12),np.array([ok,c["valid"],gap,cond,c.get("primal",0.),c.get("tight",0.)])
def bank(x,v,geo,verify=True):
    p=x["past"];old=x["alpha"][0];cap=amplitude(old);states=envs(v,x)
    ray,proof=solve(x,geo,1.)
    if verify:
        a,_=backtrack(states,p,ray)
        np.testing.assert_allclose(a,old,rtol=1.e-8,atol=1.e-12)
    cut=old.copy();cut[::6]=0
    part=old.copy();part[::6]*=.35
    cut16=cut.copy();cut16[5::6]=0
    plans=dict(coarse=old,tiny=old*.36,cut=cut,partial=part,cut16=cut16)
    meta=[proof];back=[]
    for k,r,t,h in (("scale15",.15,1.,1.),("scale0",0.,1.,1.),("scale16",.15,.40,1.),("smooth",.15,1.,1.65)):
        d,m=solve(x,geo,r,t,h);meta.append(m)
        b,z=backtrack(states,p,d);back.append(z)
        plans[k]=b
        if k in ("scale15","scale0"):
            suffix=k[5:]
            common=min(amplitude(b),cap)
            plans["match"+suffix]=d*common
            plans["same"+suffix]=d*cap
    for k,d in (("safe_cut",cut),("safe_partial",part)):
        if amplitude(d)>1.e-12:b,z=backtrack(states,p,d/amplitude(d))
        else:b,z=d.copy(),np.zeros(4)
        plans[k]=b;back.append(z)
    alpha=np.stack([plans[k]for k in KIND])
    assert np.max(abs(alpha@T.T))<.00080001 and np.isfinite(alpha).all()
    return alpha,np.stack(meta),np.stack(back),states
def preview(alpha,states,past):
    events=[]
    for a in alpha:
        z=(T@a).reshape(39,6)
        values=[]
        for w,t,y in states:
            b=project(w,t+z)
            q=sim(detached(w,b))["y"]
            values.append(flags(q,y,past))
        events.append(values)
    return np.asarray(events)
def control(x,a):
    assert a.shape[-1]==48
    z=(a@T.T).reshape(a.shape[:-1]+(39,6))
    H=np.einsum("...tca,...a->...tc",x["joint_M"].astype(float),a)
    return z,H,"full"
