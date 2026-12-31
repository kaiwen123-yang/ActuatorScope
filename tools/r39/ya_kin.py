"""Actuator-only tangent, including the actual start-of-interval telemetry, at a causal neutral orbit.
All generated changes are scoped to one private compilation. The old simulator is unchanged."""
from wt_limit import wire_source,original,sim,FunctionType,lru_cache
from mx_wykernel import compress
from zs_basis import basis,full,matrix
from wt_center import project,detached
from zk_forecast import controls
from mx_wtroutes import meter
import numpy as np
@lru_cache(None)
def partial():
    build=original.__wrapped__
    def sensor_source(cw):
        text=wire_source(cw)
        tag="h[(9+a1)*K+l]=v.tm[a1][l];"
        assert text.count(tag)==1
        # The horizon builder writes repeated command derivatives to channel 15 after this tag.
        # Replace that redundant record with joint position. Issued command derivatives equal the known basis.
        return text.replace(tag,tag+" h[(15+a1)*K+l]=q[12+a1][l];")
    new=FunctionType(build.__code__,dict(build.__globals__,controller_source=sensor_source))
    fn=new()
    return FunctionType(sim.__code__,dict(sim.__globals__,kernel=lambda:fn),argdefs=sim.__defaults__)
@lru_cache(None)
def axes():return np.ascontiguousarray(basis()[:,2:])
def info(w,x,need=True):
    # Command injection is downstream of clipping and of feedback; this is not a reference derivative.
    v=partial()(w,basis=axes(),log=need)
    y,G=full(x["h"],x["past"],v["y"],v["G"])
    if not need:return G
    a,J=compress(v,w)
    z=v["segments"].reshape(39,5,13,49)
    p=z[np.arange(39)[:,None],z[:,:,:,0].argmax(1),np.arange(13)]
    a[:,30:43]=p[:,:,0];J[:,30:43]=p[:,:,1:]
    M=meter(v);D=np.concatenate((v["jac"][::50,15:21],v["jac"][::50,3:9]),1)
    J[:,43:]=matrix()[:,12:].reshape(39,6,48)
    X=np.column_stack((a,M));K=np.concatenate((J,D),1)
    start=np.cumsum(abs(J[:,43:]).sum(1),0)==0.
    future=np.vstack((np.ones((1,48),bool),start[:-1]))
    assert abs(K[:,:49].transpose(0,2,1)[start]).max()<1.e-9
    assert abs(K[:,49:].transpose(0,2,1)[future]).max()<1.e-9
    return X,K,G,y
def sensing(w):
    # All command samples, before projection onto a temporal basis.
    blocks=[]
    for j in range(0,40,8):
        g=partial()(w,basis=np.ascontiguousarray(spline()[:,j:j+8]),log=True)
        blocks.append(np.concatenate((g["jac"][::50,15:21],g["jac"][::50,3:9]),1))
    out=np.concatenate(blocks,-1)[:,:,:234].copy()
    closed=np.arange(39)[:,None]<=np.repeat(np.arange(39),6)[None]
    assert not out.transpose(0,2,1)[closed].any()
    return out
def meter_check(w,d,step=1.e-7):
    # Separate feedback-free, envelope-respecting finite differences on non-saturated rows.
    u=controls(sim(w,log=True))
    rows=[];invalid=0
    for j in (0,5,12,24,33,46):
        a=matrix()[:,12+j].reshape(39,6)*step
        v=[project(w,u+b*a)for b in (1.,-1.)]
        if abs(v[0]-v[1]-2.*a).max()>1.e-10:
            invalid+=1;continue
        m=[meter(sim(detached(w,t),log=True))for t in v]
        estimate=(m[0]-m[1])/(2.*step);exact=d[:,:,j]
        rel=abs(estimate-exact)/(1.+abs(exact)+abs(estimate))
        rows.append([np.median(rel),np.quantile(rel,.95),rel.max()])
    return np.array(rows).reshape(-1,3),invalid
