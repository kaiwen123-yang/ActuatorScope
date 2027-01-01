"""Build finite contact forecasts at arbitrary causal cut times. No true plant state enters."""
from functools import lru_cache
import numpy as np
from mx_flow import DIR,verify
from mx_yadirect import bound
from dx_horizon import horizon_source,expansion_by_stamp,replay_horizon
from dx_surrogate import controller_source,new_kernel
from dx_replan import positions_for
from zk_io import ResponseArm,predicted_contact,model_vector,environments,snapshot
from zk_forecast import surface
from vb_signal import geometry
CUTS=(1,4,18,24,32,38)
PEAK=np.r_[4,18:30]
@lru_cache(None)
def kernel(first):
    assert first-1 in CUTS
    def factory(_):
        make=bound(horizon_source,STARTS=(first,))
        code=make(first)
        if first>20:
            # Only the remaining slide samples contribute to the suffix RMS.
            count=(46-first)*50
            assert code.count("1300.")==2
            code=code.replace("1300.",str(count)+".")
            code=code.replace("time>="+str(1000-50*first)+" && ","")
        if first<10:
            code=code.replace("const bool hold=n<","const bool hold=n>="+str(10-first)+" && n<")
        return code
    source=bound(controller_source,horizon_source=factory)
    create=bound(new_kernel.__wrapped__,controller_source=source)
    with np.load(verify(DIR/"jxcal2/fuse")/"params.npz")as f:coeff=tuple(f["effects"])
    return create(coeff)
def knots(first,start):
    assert first<=start<46
    edges=np.linspace(start,60,8)
    t=np.arange(first,64)
    B=np.stack([np.interp(t,edges,x,left=0.,right=0.)for x in np.eye(8)],1)
    assert not B[:start-first].any()and np.linalg.matrix_rank(B)==8
    return np.ascontiguousarray(B),edges.round().astype(int)
def make(a,k,mu,mat,direction,noise,minimum=None):
    # The readout has already consumed y_k. Advance only the local estimate by u_k.
    first=k+1;n=64-first;p=a.ctrl.pi;r=a.ref
    assert p.step==first
    start=k+6 if minimum is None else minimum
    basis,nodes=knots(first,start)
    obj=ResponseArm(r["q"],a.coef,a.j,True)
    obj.restore(a.obs.filter.obs.device.o.state());obj.fn=predicted_contact();obj.sub=2
    gain=np.clip(1.+mu[:6]+direction,.55,1.55)
    obj.x[:30]+=mu[11:41];obj.x[32:44]+=mu[41:53]
    obj.args[0][30:36]*=gain
    obj.step(p.last,environments(mat[:4],50))
    par=model_vector(a.geom,a.coef,a.j,True);par[30:36]*=gain
    co=expansion_by_stamp(r,first)
    u=p.preview[k:63]+positions_for(a.ctrl.offset[first:],np.full(n,a.ctrl.adjust))
    plan=np.column_stack((u,r["axis"][first:]))
    plan[0,:6]=p.committed
    ctrl=np.r_[p.ki,p.lateral,r["map"][:,:2].ravel(),p.mass,noise.reshape(-1)]
    args=tuple(np.ascontiguousarray(w,dtype=np.float64)for w in
        (par,mat,ctrl,co,r["request"][first*50:],p.last,snapshot(obj)))
    assert [t.size for t in args]==[128,7,15+n*12,co.size,200*n,6,42]and co.shape[0]==n and plan.shape==(n,12)
    return dict(fn=kernel(first),first=first,n=n,plan=plan,inputs=args,integral=p.integral,basis=basis,nodes=nodes)
def world_set(a,k,mu,spread,fallback,mode,minimum=None):
    from jx_episode import NOISE
    first=k+1
    # No access to the actual suffix. One nominal scenario and an antithetic pair.
    if mode=="physical":
        mu=np.zeros_like(mu);mat=np.r_[fallback,0.,0.,0.]
    else:mat=surface(a,dict(nominal=a.ref["nominal"]),mu)
    samples=np.random.default_rng([70317,k]).normal(size=(64-first,12))*NOISE
    degree=np.full(6,.035)if mode=="physical"else np.clip(.6*spread[:6],.015,.105)
    out=[make(a,k,mu,mat,sign*degree,sign*samples,minimum)for sign in (0.,1.,-1.)]
    return out
def simulate(v,plan=None,deriv=False,trace=False):
    # One policy change is interpolated into the reference; the virtual low-level
    # advances with its own integral, position, currents, shaft state and feedback.
    return replay_horizon(v,plan,tangent=deriv,trace=trace)
def cost(result,past):
    y=result["y"].copy();y[PEAK]=np.maximum(y[PEAK],past)
    g=result["g"]
    if g is not None:
        g=g.copy();g[PEAK[result["y"][PEAK]+1.e-7<past]]=0.
    return y,g
