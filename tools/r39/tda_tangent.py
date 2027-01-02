"""Compress local response losses for a shared causal parameter correction. Only the trainer sees future targets."""
import numpy as np
from mx_core import clip_command,plant
from ty_forecast import coefficients
from tn_kin import forecast_native,schedule_open,model_vector,identify,initial,material,system,noise
from taa_control import posterior,infer,network,context
START=16
C=10
L=47
# q, current, output velocity, transmitted torque, vertically downward force, current & torque peaks
UNITS=np.r_[np.full(6,.0008),np.full(6,.022),np.full(6,.004),np.full(6,.016),.020,np.full(6,.04),np.full(6,.032)]
WEIGHT=np.r_[np.full(6,.55),np.full(6,.65),np.full(6,.85),np.full(6,1.5),2.5,np.full(12,.45)]
def prior(d,co,nets):
    w=posterior(d,nets)
    z=w.mean.copy();z[7:]=0.
    p,fit=infer(d,co,None,2,z,1)
    ix=fit["z"]
    own=forecast_native(p,co[:C],schedule_open(d.cmd[:C]),0,refresh=3)
    innovations=(d.obs[1:]-own["obs"])/np.repeat([.00018,.018],6)
    features=np.r_[d.q,d.ref[27]-d.q,d.span,d.mass,ix,w.mean,w.sd,w.z[-1,:16],
                   d.obs.ravel(),innovations.clip(-12.,12.).ravel(),fit["start"],fit["score"]]
    return ix,features
def commands(d,r,i):
    gen=np.random.default_rng([r,i,92661])
    amp=gen.uniform(.00055,.00145)
    time=np.arange(START,48)
    g=np.linspace(START,47,7)
    waves=gen.normal(size=(6,len(g)))
    proposal=np.array([np.interp(time,g,v)for v in waves]).T
    proposal*=amp/abs(proposal).max()
    out=[d.cmd]
    for sign in (1.,-1.):
        raw=d.cmd.copy()
        for j,b in zip(time,proposal):
            raw[j]=clip_command(d.cmd[j]+sign*b,raw[j-1],d.q,.12,.025)[0]
        out.append(raw)
    return np.stack(out)
def prediction(d,co,z,u,grad=True):
    p=model_vector(d.geo,z,2)
    v=forecast_native(p,co,schedule_open(u),0,job=72 if grad else 0,refresh=3,traces=not grad)
    assert abs(v["U"]-u).max()<1.e-10
    if not grad:
        t=v["tr"];x=t[50::50]
        tau=x[:,42:48];w=x[:,18:24]
        Y=np.column_stack([x[:,12:18],x[:,24:30],w,tau,t[:,48:60].reshape(48,50,12).max(1)[:47]])
    else:Y=v["Y"]
    anchor,linear,K=coefficients(co[1:48])
    q=Y[:L,:6];w=Y[:L,12:18]
    J=linear+np.einsum("tij,tj->ti",K,q-anchor)
    vel=np.sum(J*w,axis=1)
    load=p[108]*(9.81+np.diff(vel)/.05)
    a=slice(START,L)
    y=np.column_stack([Y[a,:24],load[START-1:],Y[a,24:36]])
    assert y.shape==(31,37)
    if not grad:return y
    D=v["D"]
    # d/dz[J(q) w] = J(q) Dw + (H_z w)^T Dq, H_z is the height Hessian.
    derivative=np.einsum("ti,tik->tk",J,D[:L,12:18])+np.einsum("ti,tik->tk",np.einsum("tij,tj->ti",K,w),D[:L,:6])
    der=p[108]*np.diff(derivative,axis=0)/.05
    der[:,0]+=.21*(9.81+np.diff(vel)/.05)
    A=np.concatenate((D[a,:24],der[START-1:,None,:],D[a,24:36]),axis=1)
    return y,A
def real(r,i,h,s,d,u,den=2):
    tr,pr,g=material(r,i,"brake",h,s)
    sim=system(tr,pr,r,i,den)
    seq=np.repeat(u,50,0)
    head=sim.step(seq[:100],tr.e[:100]);sim.args[0][30:36]*=g
    v=np.vstack([head,sim.step(seq[100:],tr.e[100:])])
    prefix=v[:550:50,np.r_[12:18,24:30]]+noise(r,i,48)[:11]
    np.testing.assert_array_equal(prefix,d.obs)
    tick=v[::50];a=tick[START+1:L+1]
    current=a[:,24:30];tau=a[:,32:38]
    force=-v[:,89].reshape(48,50).mean(1)[START:L]
    y=np.column_stack([a[:,12:18],current,a[:,18:24],tau,force,v[:,59:71].reshape(48,50,12).max(1)[START:L]])
    assert y.shape==(31,37)
    # Vertical force impulse balance is independent of the inferred mass in the online model.
    check=tr.mass*(9.81+np.diff(tick[START:L+1,91])/.05)
    return y,float(np.max(abs(force-check))),tick[:START+1,:30]
def gram(d):
    v=d.reshape(-1,d.shape[-1])
    return v.T@v/len(v)
def blocks(X):
    # Two estimates, one per available history. Last coordinate is the constant term.
    assert X.shape==(2,3,31,37,68)
    same=X[:,1:]-X[:,:1]
    cross=np.concatenate((-same[0],same[1]),-1)
    crosstrue=gram(cross)
    return (np.stack([gram(x)for x in X]),np.stack([gram(x)for x in same]),crosstrue)
def case(r,i,s,nets):
    X=[];Q=[];Z=[];peak=0.
    for h in (0,1):
        d,co=context(r,i,h,2,case=s,cut=C)
        z,x=prior(d,co,nets);Q.append(x);Z.append(z)
        items=[];origin=None
        for u in commands(d,r,i):
            nominal,J=prediction(d,co,z,u)
            y,error,prefix=real(r,i,h,s,d,u);peak=max(peak,error)
            if origin is None:origin=prefix
            np.testing.assert_array_equal(prefix,origin)
            # Signed prediction minus target. This table never enters the estimator input.
            A=np.concatenate((J,(nominal-y)[...,None]),2)
            items.append(A*(WEIGHT/UNITS)[None,:,None])
        X.append(items)
    X=np.asarray(X)
    a,b,c=blocks(X)
    v=np.random.default_rng([r,i,95155]).normal(size=(2,68))*.01;v[:,-1]=1.
    B=np.einsum("hakjl,hl->hakj",X,v)
    D=B[:,1:]-B[:,:1]
    gaps=[abs(v[h]@q[h]@v[h]-np.square(data[h]).mean())for q,data in ((a,B),(b,D))for h in (0,1)]
    gaps.append(abs(v.ravel()@c@v.ravel()-np.square(D[1]-D[0]).mean()))
    assert max(gaps)<1.e-8
    row=dict(feature=np.stack(Q),z=np.stack(Z),level=a,delta=b,cross=c)
    return {k:v.astype("f")for k,v in row.items()},peak,float(max(gaps))
def pilot():
    nets=network()
    for i in (0,1):
        r=4892011;d,co=context(r,i,0,2,case="fit",cut=10)
        v,e,g=case(r,i,"fit",nets)
        print(i,e,g,{k:q.shape for k,q in v.items()})
        z,_=prior(d,co,nets)
        u=commands(d,r,i)[1]
        y,J=prediction(d,co,z,u)
        base=prediction(d,co,z,u,False)
        print("same outputs",np.max(abs(y-base),axis=0).reshape(-1).round(8))
        err=[]
        for j in (0,1,4,9,17,21,27,34,41,47,51,57,65):
            s=np.eye(67)[j]*.00005
            diff=(prediction(d,co,z+s,u,False)-prediction(d,co,z-s,u,False))/.00010
            ref=J[:,:,j];r0=abs(diff-ref)/(1.+abs(diff)+abs(ref))
            err.append(r0)
        q=np.asarray(err)
        print("all",np.quantile(q,[.5,.95,1.]),"reaction",np.quantile(q[:,:,24],[.5,.95,1.]))
