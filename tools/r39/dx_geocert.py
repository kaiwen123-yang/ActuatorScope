"""Independent dual certificate from primal SLSQP multipliers; test timing and separate constraints."""
from mx_dxgeometry import *
CERT_F=G_FILES+("mx_dxgeometry.py","dx_geocert.py",DIR/"dxgeometry/summary/done.json")
SCENES=("pressure","peak_only","rms_only","full","from1250","from1600","from2000")
def direct_bound(A,B,d,lo,hi,start=0,quadratic=True):
    # In the full 26-interval objective, absent edits before start are exactly zero.
    A=A[:,start:];B=B[:,start:]
    u=d[start:];l=lo[start:];h=hi[start:]
    if not quadratic:
        best=np.clip(u,l,h)
        return np.r_[np.zeros(start),best],0.,0.,0.
    def lag(z):return 2.*B@z-A@(z**2)
    def cost(z):return ((u-z)**2).sum()
    opt=minimize(cost,np.zeros(len(u)),jac=lambda z:2.*(z-u),
              bounds=np.column_stack([l,h]),method="SLSQP",
              constraints=[dict(type="ineq",fun=lag,jac=lambda z:2.*(B-A*z))],
              options=dict(maxiter=350,ftol=1.e-13))
    mu=np.maximum(0.,opt.multipliers[:len(A)])
    y=np.clip(opt.x,l,h)
    if lag(y).min()<-1.e-9:
        g=A@(y*y)
        safe=g>1.e-17
        if safe.any():y*=np.clip(np.min((2.*B@y)[safe]/g[safe]),0.,1.)
        if lag(y).min()<-1.e-9:y*=0.
    # Evaluate the complete Lagrange dual at any nonnegative multiplier.
    s=np.clip((u+mu@B)/(1.+mu@A),l,h)
    dual=cost(s)-mu@lag(s)
    gap=cost(y)-dual
    assert gap>=-1.e-8 and lag(y).min()>=-1.e-9 and dual>=-1.e-8,(gap,lag(y).min(),dual)
    return np.r_[np.zeros(start),y],max(0.,gap),float(np.max(mu)),float(not opt.success)

def compute_geometry(tr,v,old):
    w=v[WINDOW];y=w[:,50];shaft=w[:,32:38]
    j=jac3(tr["geo"],w[:,12:18])
    peak=v[:,65:71].max(0);cap=v[:,57].max()
    e=tr["ref"]["request"][WINDOW,3]-y
    mean=rms(e)
    assert abs(mean-old[0])<1.e-11
    d=e.reshape(26,50).mean(1)
    lo,hi,A,B=interval_qc(j,shaft,y,peak,cap)
    fmin=np.minimum(0.,np.where(y>=.1,.1-y,-y).reshape(26,50).max(1))
    fmax=np.maximum(0.,(cap-y).reshape(26,50).min(1))
    rows=[]
    for mode in SCENES:
        lowest,highest=(fmin,fmax)if mode in ("pressure","rms_only")else (lo,hi)
        first=dict(from1250=5,from1600=12,from2000=20).get(mode,0)
        z,gap,m,bad=direct_bound(A,B,d,lowest,highest,first,mode not in ("pressure","peak_only"))
        delta=np.repeat(z,50)
        changed=shaft-j*delta[:,None]
        err=rms(e-delta)
        bound=np.sqrt(max(0.,err**2-gap/len(d)))
        if mode=="full":
            assert mean-bound>=old[1]-1.e-7 and mean-err<=old[2]+1.e-7
        ep=np.max(abs(changed)-peak)
        cost=np.max((changed**2-shaft**2).sum(0)/3200.)
        if mode not in ("pressure","peak_only"):assert cost<1.e-8
        if mode not in ("pressure","rms_only"):assert ep<1.e-8
        assert err<=mean+1.e-9 and (y+delta).max()<=cap+1.e-9
        assert (y+delta).min()>-1.e-9 and ((y+delta)<.1-1.e-10).sum()<=(y<.1).sum()
        rows.append([mean-err,mean-bound,err-bound,bad,m,ep,cost])
    return np.array(rows)
