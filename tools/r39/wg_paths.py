"""State-dependent reference trajectories before the uncertain drive change; future feedback remains active."""
from wg_world import (START,T,WG,model,variant,replay_horizon,scenarios,draw_scenarios,flags,support)
from mx_wgstart import prefix,plant,sw_sample,weigh,load_control,controller,init_world
from zk_io import report,intervene,state
from zk_solve import core,scale_for,RATIOS,wrap,DRY
from zu_core import norm,unit
from of_policy import basis as spaces
from zs_basis import PEAK
from zp_move import feasible,packseq
from functools import lru_cache
import numpy as np
FILES=WG+("wg_paths.py","zk_solve.py","zu_core.py","zp_move.py","of_policy.py","zs_basis.py")
@lru_cache(None)
def basis():
    t=np.array([3,4,6,8,10,12,14,15,17,20,24,28,32,36,41,48])
    B=np.column_stack([np.interp(np.arange(T),t,z,left=0.,right=0.)for z in np.eye(len(t))])
    assert B.shape==(49,16)and not B[:3].any()
    return B
def bundle(w):
    v=[replay_horizon(dict(w,basis=np.ascontiguousarray(basis()[:,i:i+8])),tangent=True)for i in (0,8)]
    np.testing.assert_allclose(v[0]["y"],v[1]["y"],atol=1.e-11,rtol=0.)
    return dict(w=w,y=v[0]["y"],g=np.hstack([a["g"]for a in v]))
def projection(a,d,nominal,pose=1.,span="full"):
    # Same task, different points on the instantaneous position manifold.
    g=nominal["g"];assert span in ("full","brief","front","late")
    col=scale_for(nominal);col=col.max()*(col/col.max())**.45
    ref=a.ref["qr"][START:]
    off=d["meas"][-1,:6]-a.ref["qr"][START-1]
    path=ref+np.exp(-np.arange(1,T+1)[:,None]/8.)*off[None]
    knot=basis().T@path/basis().sum(0)[:,None]
    N,H,_=spaces(a.geom,knot,col)
    if pose=="state":
        u=g.reshape(30,16,6)*col
        u=u/np.maximum(1.e-12,np.linalg.norm(u,axis=(1,2),keepdims=True))
        def weight(B):
            e=np.einsum("ati,tij->atj",u,B)
            return (np.mean(e[:2]**2,(0,2))+.002)/(np.mean(e[6:]**2,(0,2))+.0005)
        ratio=np.clip((weight(N)/weight(H))**.24,.50,2.)
    else:ratio=np.full(16,pose)
    scale=col[:,None]*(H+ratio[:,None,None]*N)
    idx=np.arange(16);M=np.maximum(0.,1.-abs(idx[:,None]-idx[None,:])/1.8)
    M/=M.sum(1,keepdims=True)
    R=np.einsum("tiq,tu->tiuq",scale,M).reshape(96,96)
    # Truncation must act also on the planned Jacobian; all boundaries are knots.
    if span!="full":
        cut={"brief":10,"front":15,"late":15}[span]
        off=np.any(basis()[:cut] if span=="late" else basis()[cut:],axis=0)
        R[np.repeat(off,6)]=0.
    return R
def aim(a,d,bank,pose="state",bias=.65,span="full",reward=None,weight=0.):
    past=support(a,d)
    mat=[];goals=[]
    R=projection(a,d,bank[0],pose,span)
    for s in bank:
        M=s["g"]@R
        ok=norm(M)>1.e-10
        ok[PEAK[s["y"][PEAK]+DRY<past]]=False
        if not ok[:4].all():return np.zeros((T,6))
        Q=unit(M)
        mat.append(Q[ok]);goals.append(.25*Q[0]+.75*Q[1])
    A=np.vstack(mat)
    obj=np.mean(goals,0)
    if reward is not None:obj=obj-weight*unit(reward@R)
    v=core(A,np.zeros(len(A)),obj,bias)
    if not v.any()or (A@v).max()>=-1.e-10:return np.zeros((T,6))
    z=basis()@(R@v).reshape(16,6)
    if span=="brief":assert abs(z[10:]).max()<1.e-12;z[10:]=0.
    if span=="front":assert abs(z[15:]).max()<1.e-12;z[15:]=0.
    if span=="late":assert abs(z[:15]).max()<1.e-12;z[:15]=0.
    return z/max(1.,abs(z).max()/.00125)
def approve(a,d,bank,z):
    past=support(a,d)
    value=np.inf
    for b in bank:
        y=replay_horizon(b["w"],z)["y"]
        delta=flags(y,b["y"],past)
        if not feasible(delta):return 0.
        value=min(-delta[1],value)
    return value
def screen(a,d,bank,u):
    best=0.;v=u*0.;step=0.
    if abs(u).max()>1.e-12:
        for r in RATIOS:
            g=approve(a,d,bank,r*u)
            if g>best:best=g;v=u*r;step=r
    return v,best,step
def plan(a,d,bank,**kw):
    u=aim(a,d,bank,**kw)
    return screen(a,d,bank,u)
def shrink(a,d,bank,z,amount=.45):
    if z.any()and approve(a,d,bank,z*amount)>0.:return z*amount
    return z
def play(s,m,w,r,i,u,z=None,sub=2,rep=0,prepare=False):
    # k=14 has been heard but already committed. u starts at 18. Optional feedback replans start at u30.
    assert u.shape==(49,6)and not u[:3].any()and abs(u).max()<=.005001
    if z is not None:
        assert z.shape==(39,6)and not z[:5].any()
        assert np.max(abs(u[10:]+z))<=.005001
    a=controller(s,m,w,geometry=prepare);env=init_world(s,r,i,sub,rep)
    log=[];cmd=[];obs=[];flags0=[];sig=[]
    try:
        for k in range(64):
            y=env.sensed(k);obs.append(y)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==24 and z is not None:intervene(a,wrap(z),np.zeros(2))
            v,_,f,clip=a.step(k,y);cmd.append(v);flags0.append(clip);sig.append(f)
            if k==14:a.ctrl.pi.preview[14:63]+=u
            if prepare and k==24:return a,state(a,obs,cmd)
            log.append(env.advance(k,v))
    finally:env.reset_parameters()
    return report(a,log,sig,flags0,cmd)[0],np.stack(cmd)
