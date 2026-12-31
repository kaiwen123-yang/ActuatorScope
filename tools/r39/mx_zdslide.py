"""Match the slide-only 0.01 N threshold; do not require that reduction on the full task.
A necessary radius of a finite-response linear approximation is NOT a nonlinear guarantee."""
from mx_zdlimits import *
from dx_contactctl import DRY
def optimize(g,delay=True,eq=None,minimum=False):
    a=g[...,12 if delay else 0:].reshape(-1,30,48 if delay else 60)
    d=a.shape[-1];q=a.reshape(-1,d);row=np.tile(np.arange(30),len(a))
    rhs=np.where(row==0,-DRY/EPS,np.where(row==1,-.01/EPS if minimum else 0.,DRY/EPS))
    H=np.column_stack((q,np.zeros(len(q))if minimum else (row==1).astype(float)))
    if minimum:
        borders=np.vstack([np.eye(d),-np.eye(d)])
        H=np.vstack([H,np.column_stack((borders,-np.ones(2*d)))])
        rhs=np.r_[rhs,np.zeros(2*d)]
    scale=np.maximum(1.,np.linalg.norm(H,axis=1))
    b=rhs/scale;A=H/scale[:,None];c=np.r_[np.zeros(d),1. if minimum else -1.]
    E=None if eq is None else np.pad(eq,((0,0),(0,1)))
    bounds=[(None,None)if minimum else(-1.,1.)]*d+[(None,None)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        r=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=None if E is None else np.zeros(len(E)),
                bounds=bounds,method="highs",options={"threads":1,"primal_feasibility_tolerance":1.e-9,
                "dual_feasibility_tolerance":1.e-9})
    assert r.success,r.message
    primal=max(float((A@r.x-b).max()),float(abs(E@r.x).max())if E is not None else 0.,
               0. if minimum else float(abs(r.x[:-1]).max()-1.))
    a=r.ineqlin.marginals;l=r.lower.marginals;u=r.upper.marginals
    dual=b@a+(0. if minimum else u[:-1].sum()-l[:-1].sum())
    check=A.T@a+l+u
    if E is not None:check+=E.T@r.eqlin.marginals
    residual=max(abs(check-c).max(),(-l).max(),u.max(),a.max())
    gap=abs(r.fun-dual)
    assert max(primal,residual,gap)<1.e-5
    return float(r.x[-1]*EPS),float(primal),float(residual),float(gap)
def report(out):
    x,t=dataset("dev");geo=Geometry(x["q"][0,0,0]);rows=[];res=[];constraints=[]
    for i,g in enumerate(t["G"]):
        for name in ("after5","early","no_pose","only_pose","shared"):
            values=[];radii=[]
            for m in ((0,)if name=="shared"else (0,1)):
                h=g if name=="shared"else g[m]
                eq=None if name not in ("no_pose","only_pose")else subspace(x["q"][i,m],geo,name=="only_pose")
                for minimum in (False,True):
                    v,*error=optimize(h,name!="early",eq,minimum)
                    res.append(error)
                    if minimum:radii.append(v)
                    else:values.append(v)
            gain=min(values);radius=max(radii)
            assert (gain>.01)==(radius<EPS)
            rows.append(dict(arm=name,parent=i,slide_N=gain,linear_min_rad=radius))
        z=rows[-5:]
        assert min(z[1]["slide_N"]-z[0]["slide_N"],*(z[0]["slide_N"]-v["slide_N"]for v in z[2:]))>-1.e-8
    export(out/"individual.csv",rows)
    for scope,group in (("all",rows),("novel",[v for v in rows if v["parent"]%4>=2])):
        for name in ("after5","early","no_pose","only_pose","shared"):
            v=[a for a in group if a["arm"]==name]
            y=np.array([a["slide_N"]for a in v]);u=1.e3*np.array([a["linear_min_rad"]for a in v])
            constraints.append(dict(scope=scope,mode=name,n=len(v),above_001=int((y>.001).sum()),above_010=int((y>.01).sum()),
                 median_N=np.median(y),max_N=y.max(),required_mrad=np.median(u),
                 within_035=int((u<=.35).sum()),within_125=int((u<=1.25).sum())))
    export(out/"threshold.csv",constraints)
    result(dict(n=len(x["h"]),programs=len(res),max_errors=np.max(res,axis=0).tolist()))
def plan():return {"lp":Task("mx_zdslide.py",files=F+("mx_zdlimits.py","dx_contactctl.py")+files("dev"))}
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
