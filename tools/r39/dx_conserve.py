"""Pressure and planar tracking subject to shaft and current budgets over the full editable suffix.
All corrections are six-joint trajectories. A local convex solution still needs nonlinear verification.
"""
from dx_interval import *
from scipy.optimize import minimize
PLAN_FILES=INTERVAL_FILES+("mx_dxhcheck.py","dx_conserve.py",DIR/"dxhcheck/summary/done.json")
SCALES_H=(1.,.6,.35,.20,.1,.05,.025,.01)
def solve_frame(m,sub=2,refresh=3):
    r=replay_horizon(m,tangent=True,trace=True,sub=sub,refresh=refresh)
    y=vectors(r["history"],m["inputs"][4]);J=r["series"]
    u=1000-50*m["first"];v=u+1300
    windows=((None,0,1),(slice(u,v),0,1),(None,1,3),(slice(u,v),1,3),
             *((None,j,j+1)for j in range(3,15)))
    b=np.r_[0:4,6:18]
    values=r["y"][b]
    d2=[]
    for i,(period,first,last)in enumerate(windows):
        sl=slice(None)if period is None else period
        H=J[sl,first:last].reshape(-1,48)
        t=y[sl,first:last]
        if abs(np.linalg.norm(t)/np.sqrt(len(t))-values[i])>1.e-7:raise ArithmeticError("mismatched horizon window")
        d2.append((H.T@H)/len(t))
    vroll=2.*r["g"][b]*values[:,None]
    # One peak per 10 ms band. Never replace this by an average across axes.
    pc=r["peak"]
    cap=r["y"][np.r_[4,18:30]]
    free=cap-pc[:,:,0]
    assert np.min(free)>-1.e-9
    G=pc[:,:,1:].reshape(-1,48)
    # Separate the last 300 ms. Also compare post-release 1-ms values in the nonlinear check.
    if r["y"][5]>1.e-7:
        G=np.vstack((G,r["g"][5]))
        free=np.r_[free.ravel(),0.]
    return dict(model=m,y=r["y"],linear=vroll,gram=np.stack(d2),faces=G,slack=free.ravel(),
                sub=sub,refresh=refresh)

def motion_scales(r,trust=.00125):
    physical=r["y"][12:18]/plant.KP/.026
    return np.tile(np.clip(physical,.020,1.),8)*trust

def inequalities(record,col):
    d=record["linear"]*col
    R=record["gram"]*col[:,None]*col[None,:]
    scale=np.maximum(np.linalg.norm(d,axis=1),np.trace(R,axis1=1,axis2=2)*.05)
    active=scale>1.e-15
    assert active[:4].all()
    l=d[active]/scale[active,None]
    H=R[active]/scale[active,None,None]
    p=record["faces"]*col
    b=record["slack"]
    q=np.linalg.norm(p,axis=1)
    activep=(q>1.e-11)&(np.sum(abs(p),axis=1)>=b-1.e-11)
    A=p[activep]/q[activep,None]
    B=np.maximum(0.,b[activep])/q[activep]
    return l,H,A,B,np.where(activep)[0]%13

def joint_system(records,trust,reserve):
    col=motion_scales(records[0],trust)
    sets=[inequalities(v,col)for v in records]
    A,H,C,d,j=[np.concatenate(u)for u in zip(*sets)]
    w=np.concatenate([np.r_[1.,1.,np.full(len(t[0])-2,reserve)]for t in sets])
    return col,A,H,w,C,d,j

def improve(x,A,H,C,d,fraction=.99):
    # A feasible starting ray from a linear direction. Always include zero.
    a=(H@x*x).sum(1)
    g=A@x
    p=C@x
    if np.max(g)>1.e-10:return np.zeros_like(x)
    vals=[1.,1./max(1.e-12,abs(x).max())]
    if (a>1.e-15).any():vals.append(float(np.min(-g[a>1.e-15]/a[a>1.e-15])))
    if (p>1.e-15).any():vals.append(float(np.min(d[p>1.e-15]/p[p>1.e-15])))
    s=max(0.,min(vals))
    return x*(s*fraction)

def active_h(A,C,d,prefer):
    constraints=np.ascontiguousarray(np.vstack((A,C)))
    b=np.r_[np.zeros(len(A)),d]
    cost=np.ascontiguousarray(A[:2].mean(0))
    x=np.zeros(48);meta=np.zeros(4)
    rc=active_fn()(len(b),constraints.ctypes.data,b.ctypes.data,cost.ctypes.data,.16,prefer,130,
                     x.ctypes.data,meta.ctypes.data)
    return np.zeros(48)if rc else x

def conic_h(A,H,w,C,d,j,reserve,eps=.002):
    pins=set()
    for k in np.unique(j):
        ids=np.flatnonzero(j==k)
        pins.add(int(ids[d[ids].argmin()]))
    def obj(x):return eps*(x[:48]@x[:48])-x[-1]
    def gradient(x):return np.r_[2.*eps*x[:48],-1.]
    def inequality(x):
        z=x[:48]
        return -(A@z+(H@z*z).sum(1)+w*x[-1])
    def diff(x):return -np.column_stack((A+2.*(H@x[:48]),w))
    start=np.zeros(49);best=start.copy();evaluations=0
    for _ in range(10):
        ids=sorted(pins)
        faces=np.column_stack((C[ids],np.full(len(ids),reserve)))
        rhs=d[ids]
        constraints=[dict(type="ineq",fun=inequality,jac=diff)]
        if len(ids):constraints.append(dict(type="ineq",fun=lambda x:rhs-faces@x,jac=lambda x:-faces))
        r=minimize(obj,start,jac=gradient,method="SLSQP",bounds=[(-1.,1.)]*48+[(0.,5.)],constraints=constraints,
                options=dict(maxiter=70,ftol=1.e-9))
        evaluations+=r.nit
        x=r.x
        if not np.isfinite(x).all():break
        gap=C@x[:48]+reserve*x[-1]-d
        if gap.max(initial=0.)<1.e-7:
            if inequality(x).min()>-1.e-7 and x[-1]>1.e-8:best=x
            break
        # Iteratively add the most violated time on each axis and for the pressure peak.
        for k in np.unique(j[gap>1.e-7]):
            indices=np.flatnonzero(j==k)
            pins.add(int(indices[np.argmax(gap[indices])]))
        start=x.copy()
    return best[:48],float(best[-1]),evaluations

def action_horizon(records,method="cone",trust=.00125,reserve=.04,eps=.002):
    m=records[0]["model"];basis=m["basis"]
    col,A,H,w,C,d,j=joint_system(records,trust,reserve)
    count=0;iters=0
    if method in ("ray","linear"):
        x=active_h(A,C,d,.75)
        if method=="ray":x=improve(x,A,H,C,d)
        margin=float(-np.max(A@x))
    else:
        x,margin,iters=conic_h(A,H,w,C,d,j,reserve,eps)
    change=basis@(col*x).reshape(8,6)
    chosen=np.zeros_like(change);value=0.;used=0.
    if np.any(change):
        for step in SCALES_H:
            d0=change*step;gains=[]
            for r in records:
                v=replay_horizon(r["model"],d0,sub=r["sub"],refresh=r["refresh"])["y"];count+=1
                if not qualifies(v,r["y"]):break
                gains.append(float((r["y"][:2]-v[:2]).min()))
            else:
                chosen=d0;used=step;value=min(gains)
                break
    return chosen,np.r_[margin,count,iters,len(C),used,value,abs(chosen).max()]
