"""Short-horizon dual intervention from k=19. Same motor constraints and trajectory basis for both arms."""
import numpy as np
from zp_move import (load_control,weigh,sw_sample,plant,DRY,PEAK,scale_for,feasible)
from zk_solve import core,seal,worlds
from kv_window import extend
from dx_horizon import replay_horizon
from dx_phase import clip_command,NOISE
from zr_mask import prefix
from zu_core import unit
from mx_zxprice import PX
ZA=PX+("za_design.py","kv_window.py","dx_horizon.py","dx_phase.py")
def geometry():
    b=np.zeros((44,8))
    b[:4,:4]=np.eye(4)
    for j in range(4):
        b[4:,4+j]=np.maximum(0.,1.-abs(np.arange(4,44)-(4+2*j))/2.)
    assert not b[12:].any()
    return b
def readings(t):
    return (t["history"][50:250:50,12:18]/NOISE[6:]).reshape(-1)
def spread(x):
    return np.log1p(np.mean(np.square(x-x.mean(0,keepdims=True))))
def offer(a,obs,m,level=.00045):
    assert len(obs)==20 and a.ctrl.pi.step==20
    a.past_xy=[a.geom.terms(z[:6])[4][:2].copy()for z in obs]
    p=seal(a);B=geometry();h=worlds(p,m)[::3]
    w=[dict(v,basis=B)for v in h]
    trace=[replay_horizon(v,tangent=True,trace=True)for v in w]
    prior=np.stack([extend(z["y"],p[1])for z in trace])
    x=np.stack([readings(z)for z in trace])
    D=np.stack([(z["series"][50:250:50,3:9]/NOISE[None,6:,None]).reshape(-1,48)for z in trace])
    info=2.*np.mean((x-x.mean(0))[:,:,None]*D,axis=(0,1))/(1.+np.var(x,axis=0).mean())
    # Same feasible set and authority. The second direction also rewards a distinguishable current response.
    col=scale_for(dict(y=trace[0]["y"]));col=col.max()*(col/col.max())**.45
    col=np.tile(col,8)
    mats=[];goals=[]
    for t in trace:
        g=t["g"]*col
        use=np.linalg.norm(g,axis=1)>1.e-10
        use[PEAK[t["y"][PEAK]+DRY<p[1][1]]]=False
        assert use[:4].all()
        A=unit(g[use]);mats.append(A);goals.append(.5*A[0]+.5*A[1])
    mat=np.vstack(mats);obj=unit(np.mean(goals,0));ig=unit(info*col)
    # Fixed, independent direction for verifying d log(1+variance) / d coefficients.
    eta=np.random.default_rng(57427).normal(size=48);eta/=np.linalg.norm(eta)
    changes=B@eta.reshape(8,6)
    values=[spread(np.stack([readings(replay_horizon(v,sign*1.e-7*changes,trace=True)) for v in w]))for sign in (1.,-1.)]
    analytic=float(info@eta);difference=float((values[0]-values[1])/2.e-7)
    results=[]
    for weight in (0.,1.5):
        g=obj-weight*ig
        action=core(mat,np.zeros(len(mat)),g,1.)
        u=B@(action*col).reshape(8,6)
        u*=level/max(abs(u).max(),level)
        best=np.zeros_like(u);value=0.;scores=np.zeros(4)
        if u.any()and (mat@action).max()<0.:
            for f in (1.,.65,.4,.22,.12,.06,.03,.01):
                t=f*u
                alt=[replay_horizon(v,t,trace=True)for v in w]
                y=np.stack([extend(z["y"],p[1])for z in alt]);diff=y-prior
                if not feasible(diff).all():continue
                gain=-np.max(.5*(diff[:,0]+diff[:,1]))
                increment=spread(np.stack([readings(z)for z in alt]))-spread(x)
                if weight>0. and increment<=0.:continue
                val=gain+weight*.002*increment
                if val>value:
                    best=t;value=val;scores=np.array([gain,increment,abs(t).max(),f])
        results.append((best,scores))
    z=np.stack([s[0]for s in results])
    assert abs(z).max()<=level+1.e-12 and not z[:,12:].any()
    return np.stack((np.zeros_like(z[0]),*z)),np.stack([s[1]for s in results]),np.array([spread(x),analytic,difference])
def put(a,z):
    # Operate immediately after u19. The first adjustable reference belongs to u20.
    p=a.ctrl.pi
    assert p.step==20 and z.shape==(44,6)and abs(z).max()<=.00045001
    p.committed,clip=clip_command(p.committed+z[0],p.last,a.ref["q"])
    p.preview[20:63]+=z[1:]
    return bool(clip)
