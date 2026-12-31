"""Within-system common error, observable action contrast, and a paired empirical future floor."""
import numpy as np
from zl_tangent import project
from zs_basis import matrix
from zp_move import sim,wave
from zv_fast import build
from mx_ztfit import predict
TRAJECTORIES=("hold","joint","legacy","winner","no_cross","no_response","adapt")
MODELS=("physical","tangent","coupled","transfer","reverse","recurrent")
UNITS=(("force_N",0,1.),("current_A",slice(3,9),1.),("torque_Nm",slice(9,15),1.),("command_mrad",slice(43,49),1000.))
def advertised(ctx,nets,moves):
    p,b,_,lift,_,x=ctx;w=b[0]["v"]
    virtual=np.stack([wave(sim(w,z,log=True)["h"],w["args"][4])for z in moves])
    lifted=lift.forecast(virtual,moves)
    assert not moves[0].any()
    L=matrix()
    delta=np.linalg.lstsq(L,moves.reshape(len(moves),-1).T,rcond=1.e-11)[0]
    assert abs(L@delta-moves.reshape(len(moves),-1).T).max()<1.e-10
    def neural(group):
        q=predict(build(x),group,keep_response=True)
        z=q["z"][0,0].astype(float)
        dt=(q["W"][0,0].astype(float)@delta).transpose(2,0,1)
        return project(z[None]+dt)
    a=neural(nets["coupled"]);g=neural(nets["recurrent"])
    # Diagnostic crossings change only which *forecast* supplies the zero-reference level.
    return np.stack([virtual,lifted,a,lifted[:1]+a-a[:1],a[:1]+lifted-lifted[:1],g])
def pieces(pred,measured,indices):
    # pred[model,policy,time,channel], two fresh lower trajectories for each policy.
    p=pred[:,None,indices];v=measured[None,:,indices]
    err=p-v;channels=[]
    for tag,s,u in UNITS:
        e=(err[...,s]*u).reshape(len(pred),2,len(indices),-1)
        h=e.mean(2,keepdims=True);r=e-h
        m=lambda q:(q*q).mean((1,2,3))
        total=m(e);shared=m(h);specific=m(r)
        delta=e[:,:,1:]-e[:,:,:1]
        empirical=m((delta[:,0:1]-delta[:,1:])*.5)
        irreducible=m(r-r.mean(1,keepdims=True))
        assert np.allclose(shared+specific,total,atol=1.e-14,rtol=1.e-9)
        assert np.allclose(m(delta.mean(1,keepdims=True))+empirical,m(delta),atol=1.e-15)
        assert np.allclose(m(r.mean(1,keepdims=True))+irreducible,specific,atol=1.e-15)
        channels.append(np.stack([total,shared,specific,m(delta),empirical,irreducible],-1))
    return np.stack(channels,1)
def force_terms(pred,y):
    # Fold the common hold-level error and wrong action contrast into squared slide error.
    x=y[None,:,:1,:21,15];d=y[None,:,:, :21,15]-x
    q=pred[:,None,:1,:21,15]-x
    t=pred[:,None,:,:,15][:,:,:,:21]-pred[:,None,:1,:21,15]-d
    mean=lambda z:z.mean(-1)
    shared=2.*mean(q*d);specific=2.*mean((x+d)*t)+mean(t*t)
    mixed=2.*mean(q*t)
    full=mean((x+q+d+t)**2-(x+q)**2-(x+d)**2+x**2)
    peak=abs(shared+specific+mixed-full).max()
    assert peak<1.e-11
    return np.stack((full,shared,specific,mixed),-1),float(peak)
