"""Diagnostic pressure/shaft feasibility at an idealized fixed kinematic trajectory.
This is NOT an executable contact command or a lower bound on a robot allowed to move.
"""
from mx_dxservotune import *
from scipy.optimize import minimize
G_FILES=SFILES+("mx_dxservotune.py","dx_geometry.py",DIR/"dxservotune/summary/done.json")
WINDOW=slice(1000,2300)
BASE_MODES=(("static",34),("impulse",32))
def jac3(g,poses):
    model,data=g.model,g.data
    link=model.body("link6").id
    out=[];J=np.zeros((3,6))
    for q in poses:
        data.qpos[:]=q
        mj.mj_kinematics(model,data);mj.mj_comPos(model,data)
        pos=data.xpos[link]+data.xmat[link].reshape(3,3)@plant.POINT
        mj.mj_jac(model,data,J,None,pos,link)
        out.append(J[2].copy())
    return np.stack(out)

def interval_qc(j,t,f,peak,cap):
    # The actual slope J_z and actual torque are held at each 1 ms sample.
    # Within each 50 ms interval the idealized pressure correction is constant.
    active=abs(j)>1.e-11
    den=np.where(active,j,1.)
    x1=(t-peak)/den;x2=(t+peak)/den
    L=np.where(active,np.minimum(x1,x2),-np.inf)
    U=np.where(active,np.maximum(x1,x2),np.inf)
    lower=np.maximum(L.max(1),np.where(f>=.1,.1-f,-f))
    upper=np.minimum(U.min(1),cap-f)
    assert lower.max()<1.e-9 and upper.min()>-1.e-9
    lo=np.minimum(lower.reshape(26,50).max(1),0.)
    hi=np.maximum(upper.reshape(26,50).min(1),0.)
    A=(j*j).reshape(26,50,6).mean(1).T
    B=(j*t).reshape(26,50,6).mean(1).T
    keep=A.sum(1)>1.e-16
    normal=np.maximum(np.linalg.norm(B[keep],axis=1),np.linalg.norm(A[keep],axis=1)*.2)
    return lo,hi,A[keep]/normal[:,None],B[keep]/normal[:,None]

def solve_box(A,B,d,lo,hi):
    # Primal sum ||z-d||^2. Every evaluated dual point is a valid lower bound.
    def inner(lam):
        z=np.clip((d+lam@B)/(1.+lam@A),lo,hi)
        g=A@(z*z)-2.*B@z
        return z,((z-d)**2).sum()+lam@g,g
    def dual(lam):
        z,v,g=inner(lam)
        return -v,-g
    def cost(z):return ((z-d)**2).sum()
    def constraints(z):return 2.*B@z-A@(z*z)
    bounds=np.column_stack((lo,hi))
    z0=np.zeros(len(d))
    baseline=cost(z0)
    opt=minimize(dual,np.zeros(len(A)),jac=True,method="L-BFGS-B",bounds=[(0.,None)]*len(A),
             options=dict(maxiter=350,ftol=1.e-14,gtol=1.e-11,maxls=60))
    lam=np.maximum(opt.x,0.)
    candidate,lower,g=inner(lam)
    points=[z0,candidate]
    if np.max(g)>1.e-10 or cost(candidate)-lower>1.e-8:
        more=minimize(cost,z0,method="SLSQP",jac=lambda z:2.*(z-d),bounds=bounds,
              constraints=[dict(type="ineq",fun=constraints,jac=lambda z:2.*(B-A*z))],
              options=dict(maxiter=140,ftol=1.e-13))
        points.append(more.x)
    best=z0;value=baseline
    for p in points:
        z=np.clip(p,lo,hi)
        if constraints(z).min()<-1.e-10:
            # Scaling towards the known feasible zero enforces the quadratic budgets.
            a=A@(z*z);b=2.*B@z
            index=a>1.e-17
            if index.any():z=z*max(0.,min(1.,float(np.min(b[index]/a[index]))))
        if constraints(z).min()>=-1.e-9 and cost(z)<value:best=z;value=cost(z)
    assert value>=lower-1.e-8 and lower>=-1.e-8,(value,lower)
    return best,max(0.,min(lower,value)),value,bool(opt.success),float(lam.max())

def geometry_diagnostic(tr,record):
    v=record[0];w=v[WINDOW];f=w[:,50];t=w[:,32:38]
    j=jac3(tr["geo"],w[:,12:18])
    for k in (0,355,1014,1299):
        np.testing.assert_allclose(j[k],tr["geo"].terms(w[k,12:18])[3][2],atol=1.e-12)
    peak=v[:,65:71].max(0);cap=v[:,57].max()
    e=tr["ref"]["request"][WINDOW,3]-f
    d=e.reshape(26,50).mean(1)
    floor=np.mean((e-np.repeat(d,50))**2)
    lo,hi,A,B=interval_qc(j,t,f,peak,cap)
    z,lower,upper,success,lm=solve_box(A,B,d,lo,hi)
    # Check the candidate directly in the original units, with the ungrouped samples.
    delta=np.repeat(z,50)
    shaft=t-j*delta[:,None]
    energy=np.sum(shaft**2-t**2,0)/3200.
    increase=abs(shaft).max(0)-peak
    assert np.max(energy)<1.e-8 and np.max(increase)<1.e-8
    assert min(f+delta)>-1.e-9 and max(f+delta)<=cap+1.e-9
    assert ((f+delta)<.1-1.e-10).sum()<=(f<.1).sum()
    feasible=np.sqrt(floor+upper/len(d))
    bound=np.sqrt(floor+lower/len(d))
    assert abs(rms(e-delta)-feasible)<1.e-10
    orig=rms(e)
    # At a fixed sample, any torque transfer respecting all absolute magnitudes
    # must point both ways if tau_i * j_i take opposite signs.
    pos=(t*j>1.e-10).any(1)
    neg=(t*j< -1.e-10).any(1)
    conflict=pos&neg
    def along(r):
        v=r.copy();a=A@(v*v);b=2.*B@v
        scale=1.
        if (a>1.e-16).any():scale=min(scale,np.min(b[a>1.e-16]/a[a>1.e-16]))
        if (v>0.).any():scale=min(scale,np.min(hi[v>0.]/v[v>0.]))
        if (v<0.).any():scale=min(scale,np.min(lo[v<0.]/v[v<0.]))
        return orig-rms(e-np.repeat(np.clip(scale,0.,1.)*v,50))
    return np.array([orig,orig-feasible,orig-bound,feasible-bound,conflict.mean(),along(d),along(d-d.mean()),
             orig-np.sqrt(floor),np.max(energy),np.max(increase),int(success),lm,np.count_nonzero(abs(z)>1.e-6)])
