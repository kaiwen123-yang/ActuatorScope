"""Causal screening and recording of counterfactual outcomes from the planner only.
No access to hidden plant parameters, test futures, or outcomes of other candidate plans."""
import numpy as np
from zm_ensemble import (PFILES,belief,make,surface,draw_scenarios,noise,linearize,spline,derive,
             learned,direction,RATIOS,DRY,sim,flags,PEAK,cost,models,wave,support,ensemble,
             load_control,weigh,wrap,episode,sw_sample,plant)
from zk_io import state,probe,controller,init_world
from mx_core import Geometry
from zl_tangent import rows
from of_policy import basis as pose_basis
from zk_solve import scale_for
from mx_flow import DIR
ZP_FILES=PFILES+("zp_move.py","of_policy.py")
SHAPES=("equal","posture","path")
TAPS=(0,2)
def collect(s,m,w,r,i,tap):
    # Only this wrapper interacts with the simulation harness on the way to the observation cut.
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];cmd=[]
    try:
        for k in range(25):
            y=env.sensed(k);obs.append(y)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            u=a.step(k,y)[0];cmd.append(u)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return a,state(a,obs,cmd)
def record(a,d,nets):
    mu,sd=belief(d,nets);co=a.context_table()[5:].copy()
    v=make(a,d,mu[:6],surface(a,d),mu,co)
    ctx=dict(ports=d["per"],past=np.concatenate((d["obs"],d["memory"]),-1),
             diag=np.r_[d["diag"],mu[:11],sd[:11]])
    return v,ctx,support(a,d),a.geom,a.ref["qr"][25:].copy(),d["meas"][-1,:6]-a.ref["qr"][24]
def rays(b,net,past,geo,qr,offset,lag=5,extra=()):
    # Estimate future posture from the measured pose residual before planning a direction.
    q=qr+np.exp(-np.arange(1,40)[:,None]/8.)*offset[None,:]
    group=b+[net]if net is not None else b
    schedule=np.ones(39);schedule[:lag]=0.
    out=[]
    for name in SHAPES+tuple(extra):
        opts=dict(equal=(1.,1.),posture=(2.5,1.),path=(.30,1.),puretask=(0.,1.),purenull=(1.,0.))
        nu,ta=opts[name]
        u=direction(group,past,geo,q if name!="equal"else qr,width=8.,axis=.45,window=schedule,null=nu,task=ta)
        assert not u[:lag].any()
        out.append(u)
    return np.stack(out)
def worlds(v):
    return [v]+[noise(v,k)for k in draw_scenarios(39,seed=490801,count=1)[1:]]
def physics(packet):
    v,ctx,past,geo,qr,offset=packet
    central,G=linearize(v)
    b=[central]+[derive(w,spline())for w in worlds(v)[1:]]
    return b,G
def pool(b,u):
    # Shape is number of candidate policies x 3 physical scenarios x 31 costs.
    forecast=[];tr=[]
    for mv in u:
        z=sim(b[0]["v"],mv,log=True)
        forecast.append([z["y"]]+[sim(t["v"],mv)["y"]for t in b[1:]])
        tr.append(wave(z["h"],b[0]["v"]["args"][4]))
    return np.stack(forecast),np.stack(tr)
def forecast(b,lift,u,past,raw,tr):
    z=lift.forecast(tr,u)
    bh=np.r_[cost(lift.base),b[0]["y"][-1]]
    costs=np.concatenate((raw,np.concatenate((cost(z),raw[:,0,30:]),1)[:,None]),1)
    base=np.stack([w["y"]for w in b]+[bh])
    return dict(move=u,base=base,delta=flags(costs,base,past),zero=costs-base,trace=tr,corrected=z)
def feasible(d):
    return (d[...,:2].max(-1)<-DRY)&(d[...,2:].max(-1)<=DRY)
def best(q,num,with_net=True):
    d=q["delta"] if with_net else q["delta"][:,:3]
    d=d.max(1)
    ok=feasible(d)
    width=len(d)//num
    value=np.where(ok,-d[:,1],0.).reshape(num,width)
    pick=value.argmax(1)+np.arange(num)*width
    return pick,value.max(1),ok
def packseq(seq):
    return {k:np.stack([a[k]for a in seq])for k in seq[0]}
def menu(packet,b,G,lift,net,lag=5,extra=(),training=True):
    v,ctx,past,geo,qr,offset=packet
    h=rays(b,net,past,geo,qr,offset,lag,extra)
    grid=h[:,None]*np.array(RATIOS)[None,:,None,None]
    z=grid.reshape(-1,39,6)
    d=forecast(b,lift,z,past,*pool(b,z))
    ids,scores,ok=best(d,len(h),net is not None)
    # Preserve the old solution. If a direction was entirely rejected, keep a training-only example.
    winner=z[ids].copy();win=winner.copy()
    if training:win[scores==0.]=h[scores==0.]*.5
    else:win[scores==0.]=0.
    cap=np.minimum(1.,.00035/np.maximum(1.e-10,abs(win).max((1,2))))
    # Training includes a deliberately unchecked larger response for extrapolation diagnostics.
    factors=(np.ones(len(h)),np.full(len(h),.36),cap)
    if training:factors=(*factors,np.full(len(h),1.55))
    bank=np.concatenate([np.zeros((1,39,6))]+[win*f[:,None,None]for f in factors])
    q=forecast(b,lift,bank,past,*pool(b,bank))
    d=q["delta"]if net is not None else q["delta"][:,:3]
    valid=feasible(d.max(1));assert not valid[0] and not bank[:,:lag].any()
    assert np.array_equal(valid[1:1+len(h)] & (scores>0.),scores>0.)
    # Pose decomposition is diagnostic, never obtained from the hidden system.
    x=scale_for(b[0]);x=x.max()*(x/x.max())**.45
    qr=qr+np.exp(-np.arange(1,40)[:,None]/8.)*offset[None,:]
    N,T,_=pose_basis(geo,qr,x)
    pose=np.einsum("tij,ntj->nti",N,bank/x)*x
    assert abs(np.einsum("tij,ntj->nti",T+N,bank/x)*x-bank).max()<1.e-10
    return dict(**q,valid=valid,score=scores,past=past,angles=pose,
          info=ctx["diag"],history=np.column_stack((ctx["ports"].reshape(25,-1),ctx["past"])))
def legal(a,d,nets,reader,lag=5):
    packet=record(a,d,nets);b,G=physics(packet)
    lift,net,_=learned(packet[0],packet[1],b[0],G,reader)
    return menu(packet,b,G,lift,net,lag)
