"""Optimize a bounded deviation in the original synchronized actuator coordinates."""
import numpy as np
from scipy.optimize import minimize
from zs_basis import matrix
from vd_world import simulate,world_set,cost
from vd_plan import shape
from mx_vbfit import infer
from vb_signal import sense
from zk_io import report,init_world
from yc_feedback import Shadow
BASIS=matrix()[:,12:].reshape(39,6,8,6)[:,0,:,0].copy(order="C")
T=matrix()[:,12:]
def model(a,k,obs,net):
    x=np.stack(obs);assert len(x)==k+1
    v,b,_=infer(x[None],net)
    z=x[:,53:66];past=np.r_[abs(z[:,0]).max(),abs(x[:,35:41]).max(0),abs(z[:,7:]).max(0)]
    views=world_set(a,k,v[0,-1],b[0,-1],None,"paired")
    t=k-24;grid=BASIS[t:].copy()
    if k==32:grid[:,:3]=0.
    for w in views:
        w["basis"]=grid
        w["nodes"]=np.maximum(k+1,np.rint(np.linspace(30,63,8))).astype(int)
    return views,past
def evaluate(w,u,move,derivative):
    # Explicit dynamics, no hidden future. Preserve the physical command constraints.
    tape=w["plan"].copy();tape[:,:6]=u+move;tape[:,6:]=0.
    p,m,c,*rest=w["inputs"];ctl=c.copy();ctl[:2]=0.
    obj=dict(w,plan=tape,inputs=(p,m,ctl,*rest),integral=0.)
    return simulate(obj,deriv=derivative,trace=derivative)
def solve(w,geom,alpha,guard=True):
    worlds,past=w;first=worlds[0]["first"];t=first-25;B=worlds[0]["basis"]
    z=(T@alpha).reshape(39,6)[t:]
    assert len(z)==len(B)
    cap=float(abs(T@alpha).max())
    if cap<1.e-9:return alpha,np.zeros(8)
    assert abs(z).max()<=cap+1.e-9
    tapes=[];base=[];old=[];grad=[];nominal=None
    for q in worlds:
        # At a new cut the first base command is already available from the synchronized law.
        p=simulate(q,trace=True);u=p["history"][::50,6:12].copy()
        g=evaluate(q,u,z,True)
        if nominal is None:nominal=g
        val,G=cost(g,past)
        tapes.append(u);base.append(cost(p,past)[0]);old.append(val);grad.append(G)
    G=np.stack(grad);origin=np.stack(base);gap=np.stack(old)-origin
    H,N,P,L=shape(geom,worlds[0],G.mean(0),nominal,True)
    norms=np.linalg.norm(G,axis=2)
    A=G/np.maximum(norms[...,None],1.e-9)
    variation=(A-A.mean(0)).reshape(-1,48)
    reg=variation.T@variation
    H+=2.*48*reg/max(np.trace(reg),1.e-10)
    # Protect the non-worsening envelope; in new worlds penalize existing violations.
    scale=cap*.26
    slack=gap[:,:30]/np.maximum(norms*scale,1.e-10)
    active=norms>1.e-8
    mu=np.r_[.6,1.,.4,.4,.3,.1,np.full(12,.44),np.full(12,.3)]
    j1=[6,12,18,24]
    if guard:mu[j1]*=1.6
    model=alpha/scale
    penalties=np.ones(48)
    if guard:penalties[::6]=2.4
    D=np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48)
    H+=.25*D.T@D
    bias=.26*A[:,0].mean(0)+.74*A[:,1].mean(0)-.05*L/max(np.linalg.norm(L),1.e-10)
    ell=np.column_stack((A[active],np.broadcast_to(mu,active.shape)[active]))
    # Zero is feasible. A violation must not increase; a feasible row keeps half its reserve.
    rhs=np.clip(-.5*slack[active],0.,3.)
    def obj(x):
        d=x[:-1];u=H@d;v=penalties*(model+d)
        return .12*d@u+bias@d+.012*(model+d)@v-1.5*x[-1],np.r_[.24*u+bias+.024*v,-1.5]
    # Coefficient bounds imply bounds on the realized interpolated position.
    coef=max(abs(alpha).max(),cap)
    low=np.maximum(-1.,(-coef-alpha)/scale);high=np.minimum(1.,(coef-alpha)/scale)
    if t:low[:18]=0.;high[:18]=0.
    bounds=[*zip(low,high),(0.,2.)]
    o=minimize(obj,np.zeros(49),jac=True,method="SLSQP",bounds=bounds,
        constraints=dict(type="ineq",fun=lambda x:rhs-ell@x,jac=lambda x:-ell),
        options=dict(ftol=1.e-8,maxiter=45))
    ok=bool(o.success and abs(o.x[:-1]).max()>1.e-7 and (ell@o.x-rhs).max()<=1.e-6)
    def penalty(delta):
        excess=np.maximum(delta[:,:30]-1.e-7,0.)/np.maximum(norms*scale,1.e-8)
        if guard:excess[:,j1]*=2.
        return float(excess.max()+.4*excess.sum()/len(excess))
    oldrisk=penalty(gap);oldslide=-gap[:,1].mean()
    best=alpha;factor=0.;risk=oldrisk;slide=oldslide
    if ok:
        for f in (1.,.5,.2,.08):
            candidate=alpha+f*scale*o.x[:-1]
            move=(T@candidate).reshape(39,6)
            if abs(move).max()>cap+1.e-10:continue
            assert abs(move[:t+5]-(T@alpha).reshape(39,6)[:t+5]).max()<1.e-12
            new=np.stack([cost(evaluate(q,u,move[t:],False),past)[0]for q,u in zip(worlds,tapes)])-origin
            value=penalty(new);benefit=-new[:,1].mean()
            if (new[:,:2]>np.maximum(gap[:,:2],-1.e-7)+1.e-8).any():continue
            if (new[:,30]>np.maximum(0.,gap[:,30])+1.e-8).any():continue
            if guard and (new[:,j1]>np.maximum(0.,gap[:,j1])+1.e-7).any():continue
            if value>oldrisk+1.e-6 or benefit<oldslide-1.e-7:continue
            best=candidate;factor=f;risk=value;slide=benefit;break
    return best,np.array([ok,factor,oldrisk,risk,oldslide,slide,abs(T@(best-alpha)).max(),o.x[-1]])
def cmdmaps(a,M):
    return (T@a).reshape(39,6),np.einsum("tca,a->tc",M,a)
def branch(s,r,i,m,w,net,den,rep,alpha,M,R,kinds):
    z,H=cmdmaps(alpha,M)
    a=Shadow(s,m,w,0,z,H,R);obs=[];cmd=[];sig=[];hits=[];log=[]
    env=init_world(s,r,i,den,rep);details=[];coeff=alpha
    try:
        for k in range(64):
            y=env.sensed(k);j=k-25
            clean=y
            if j>=6:clean=y-(a.H[j]+R[j,:,:6*j]@a.residual[:6*j])
            u,hold,q,hit=a.step(k,y);obs.append(sense(a.base,k,clean,hold))
            if k in kinds:
                W=model(a.base,k,obs,net)
                new,meta=solve(W,a.base.geom,coeff,kinds[k])
                newz,newH=cmdmaps(new,M)
                assert abs(newz[:max(0,k-19)]-a.v[:max(0,k-19)]).max()<1.e-10
                assert abs(newH[:k-18]-a.H[:k-18]).max()<1.e-8
                a.v,a.H=newz,newH;coeff=new;details.append(meta)
            cmd.append(u);sig.append(q);hits.append(hit);log.append(env.advance(k,u))
    finally:env.reset_parameters()
    assert a.bounds<=a.size+1.e-9 and a.frozen==0.
    y,_=report(a.live,log,sig,hits,cmd)
    return dict(y=y,u=np.stack(cmd),stats=np.array(details),coeff=coeff)
