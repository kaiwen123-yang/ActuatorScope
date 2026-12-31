"""First-order ceilings with ideal information. Never a deployable controller or acceptance score."""
from zs_read import READ,IDX,EPS,files,basis,dataset,DIR,verify,result,Task,np
from mx_core import Geometry
from qx_stats import export
from scipy.optimize import linprog,OptimizeWarning
from pathlib import Path
import warnings,os
F=READ+("mx_core.py","qx_stats.py")
def solve(g,delay=True,eq=None):
    # Dimensionless box, componentwise coefficient bound 30 microradians.
    # Units for the optimized guaranteed force change are N. Normalize for LP conditioning only.
    col=12 if delay else 0
    s=g[...,col:].reshape(-1,30,60-col)
    A=s.reshape(-1,s.shape[-1]);task=np.tile(np.arange(30)<2,len(s))
    # Rows of zero derivative are kept conceptually as non-increase, never strict improvement.
    length=np.linalg.norm(A,axis=-1)
    keep=task|(length>1.e-10)
    H=np.column_stack((A,task.astype(float)))[keep]
    H=H/np.maximum(1.e-8,np.linalg.norm(H,axis=-1,keepdims=True))
    d=H.shape[1];cost=np.r_[np.zeros(d-1),-1.]
    E=None if eq is None else np.pad(eq,((0,0),(0,1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        r=linprog(cost,A_ub=H,b_ub=np.zeros(len(H)),A_eq=E,b_eq=None if E is None else np.zeros(len(E)),
              bounds=[(-1.,1.)]*(d-1)+[(None,None)],method="highs",
              options={"threads":1,"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})
    if not r.success:raise ArithmeticError(r.message)
    a=r.x[:-1]
    edge=0. if E is None else abs(E@r.x).max()
    primal=max(float((H@r.x).max()),float(edge),float(abs(a).max()-1.))
    # Dual objective, stationarity and signs are checked independently in the normalized problem.
    l=r.lower.marginals;u=r.upper.marginals;z=r.ineqlin.marginals
    dual=-l[:-1].sum()+u[:-1].sum()
    h=H.T@z+l+u
    if E is not None:h+=E.T@r.eqlin.marginals
    residual=max(float(abs(h-cost).max()),float((-l).max()),float(u.max()),float(z.max()))
    gap=abs(r.fun-dual)
    assert max(primal,residual,gap)<1.e-6,(primal,residual,gap)
    return r.x[-1]*EPS,primal,residual,gap
def subspace(q,geo,pose):
    phi=basis()[:,2:];source=phi.T@q/phi.sum(0)[:,None]
    eq=np.zeros((24,48))
    for j,z in enumerate(source):
        J=geo.terms(z)[3]
        U,s,V=np.linalg.svd(J,full_matrices=True);assert s[-1]>1.e-7
        # pose=True permits only the position-null component, suppressing the other three.
        eq[j*3:j*3+3,j*6:j*6+6]=V[:3]if pose else V[3:]
    return eq
def study(out):
    x,t=dataset("dev");geo=Geometry(x["q"][0,0,0])
    rows=[];stats=[];max_gap=0.;trace=[]
    for j,g in enumerate(t["G"]):
        def solution(grad,*args):
            p,*errors=solve(grad,*args);trace.append(errors);return p
        common=solution(g)
        level=[];known=[]
        for m in range(2):
            y=g[m]
            single=min(solution(y[h])for h in (0,1))
            pair=solution(y);early=solution(y,False)
            null=solution(y,True,subspace(x["q"][j,m],geo,True))
            path=solution(y,True,subspace(x["q"][j,m],geo,False))
            max_gap=max(max_gap,common-pair,pair-single,pair-early,null-pair,path-pair)
            level.append(pair);known.append(single)
            rows.append(dict(parent=j,drive=j%4,mechanism=m,noise_known=single,after5=pair,early=early,
                   no_pose=path,only_pose=null,shared=common))
    assert max_gap<1.e-8,max_gap
    for group,h in (("all",rows),("known",[v for v in rows if v["drive"]<2]),
                    ("novel",[v for v in rows if v["drive"]>=2])):
        for field in ("noise_known","after5","early","no_pose","only_pose","shared"):
            values=np.array([v[field]for v in h]).reshape(-1,2)
            v=np.min(values,axis=1)
            stats.append(dict(group=group,mode=field,n=len(v),possible=int((v>1.e-7).sum()),above_001=int((v>.001).sum()),
                above_010=int((v>.01).sum()),mean_N=v.mean(),p10_N=np.quantile(v,.10),median_N=np.median(v),p90_N=np.quantile(v,.90)))
    export(out/"limits.csv",stats);export(out/"systems.csv",rows)
    result(dict(parents=len(x["h"]),programs=len(trace),radius=EPS,monotone=max_gap,
                max_primal=max(v[0]for v in trace),max_dual=max(v[1]for v in trace),gap=max(v[2]for v in trace)))
def plan():return {"lp":Task("mx_zdlimits.py",files=F+files("dev"))}
if __name__=="__main__":study(Path(os.environ["MX_OUT"]))
