"""Counterfactual calibration at a predicted HOLD command. No teacher signal is used for deployment.
A temporary calibration pass writes a separate reference tape; the original physical kernel takes all derivatives."""
from types import FunctionType
from functools import lru_cache
from zk_forecast import kernel as original,sim,controls
from dx_surrogate import controller_source
from dx_phase import clip_command
from zk_solve import derive,spline
from mx_ztfit import predict,load as local
from ze_expand import anchored
from zv_fast import build
from mx_wdtrial import TRAIN
from zs_basis import matrix,full
import numpy as np
SRC=TRAIN+("wt_center.py","zk_forecast.py","dx_horizon.py","dx_surrogate.py","dx_contact_step.cpp","dx_rate.inc")
def calibration_source(cw):
    code=controller_source(cw)
    key="const double raw=policy[j]+carry[j];"
    assert code.count(key)==1
    # Input is a writable copy, holding a feasible target command. No caller's controller state is mutated.
    return code.replace(key,"const double raw=policy[j]; const_cast<double*>(policy)[j]=raw-carry[j];")
@lru_cache(None)
def warm():
    create=original.__wrapped__
    make=FunctionType(create.__code__,dict(create.__globals__,controller_source=calibration_source))
    fn=make()
    return FunctionType(sim.__code__,dict(sim.__globals__,kernel=lambda:fn),argdefs=sim.__defaults__)
def project(w,goal):
    assert goal.shape==(39,6)and np.isfinite(goal).all()
    # Reversible controller always holds u25 at the actually committed value.
    q0=w["args"][0][90:96]
    # Motor origin follows 15 six-vectors in dx_rate.inc. Cross-check each emitted trajectory in the unchanged simulator.
    v=[w["plan"][0,:6].copy()]
    for raw in goal[1:]:
        z,cap=clip_command(raw,v[-1],q0)
        v.append(z)
    return np.stack(v)
def retarget(w,goal):
    target=project(w,goal)
    tape=w["plan"].copy(order="C");tape[:,:6]=target
    new=dict(w,plan=tape)
    alignment=warm()(new,log=True)
    attained=controls(alignment)
    check=sim(new,log=True)
    err=max(float(abs(controls(check)-target).max()),float(abs(attained-target).max()))
    if err>1.e-7:raise ValueError(("controller mismatch",err))
    return new,err
def detached(w,u):
    p,m,c,*rest=w["args"]
    t=w["plan"].copy();t[:,:6]=u;t[:,6:]=0.
    v=c.copy();v[:2]=0.
    return dict(w,args=(p,m,v,*rest),plan=t,integral=0.)
def derivatives(w,x,goal):
    # Conditional recomputation of the feedback derivative in the new operating trajectory.
    aligned,err=retarget(w,goal)
    out=derive(aligned,spline())
    lost=derive(detached(w,project(w,goal)),spline())
    gap=float(abs(out["y"]-lost["y"]).max())
    assert gap<1.e-7
    g=full(x["h"],x["past"],out["y"],out["G"])[1]@matrix()
    direct=full(x["h"],x["past"],lost["y"],lost["G"])[1]
    return g,direct,err,gap
def neural(x,m):
    z=predict(build(x),m,keep_response=True)
    y=z["z"][0,0,:,43:49].astype(float)
    J=z["W"][0,0,:,43:49,:].reshape(234,60).astype(float)
    assert y.shape==(39,6) and J.shape==(234,60)
    return y,J
