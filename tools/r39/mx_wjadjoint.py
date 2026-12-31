"""Independent checks of the local adjoint using signed physical cones before observing issue outcomes."""
from wj_project import np,torch,solve,project,RESERVE
from wa_metrics import fields
from zk_solve import core
from mx_flow import DIR,verify,result,dep,Task
from qx_stats import export
from wa_fields import unit,length
from pathlib import Path
import json,os,sys
SOURCES=("wj_project.py","dx_activeqp.cpp","wa_metrics.py","wa_fields.py","mx_wjadjoint.py","lh_freedom.py","zk_solve.py",
      DIR/"wabase/fit/done.json","qx_stats.py")
def cases():
    q=fields("fit")
    # First two physical sources and the other two estimated hypotheses.
    A=q["anchor"].astype(float).reshape(-1,120,48)
    mask=length(A)>.001
    A=unit(A)*mask[...,None]
    d=-.8*unit(A[:,1]+.18*A[:,0])
    return A,d
def check(A,d,name,gen):
    n=len(A)
    u,L,W,e=solve(A,d)
    valid=e[:,4]==0
    legacy=[]
    for a,x,v,ok in zip(A,d,u,valid):
        w=core(a[length(a)>1.e-10],np.zeros(int((length(a)>1.e-10).sum())),-x,1.)
        if ok:
            assert w.any()
            legacy.append(abs(v/abs(v).max()-w).max())
    assert legacy and max(legacy)<1.e-5,max(legacy)
    a=torch.tensor(A,requires_grad=True);t=torch.tensor(d,requires_grad=True)
    z,p=project(a,t);h=gen.normal(size=u.shape)
    (z*torch.tensor(h)).sum().backward()
    rows=[]
    for term in ("both","objective","matrix"):
        V=gen.normal(size=A.shape)*(.02 if term!="objective"else 0.)*(length(A)>1.e-10)[...,None]
        U=gen.normal(size=d.shape)*(.10 if term!="matrix"else 0.)
        expected=(a.grad.numpy()*V).sum((1,2))+(t.grad.numpy()*U).sum(1)
        for eps in (1.e-5,1.e-6,1.e-7):
            x,l,_,m=solve(A+eps*V,d+eps*U)
            y,k,_,b=solve(A-eps*V,d-eps*U)
            stable=valid&(m[:,4]==0)&(b[:,4]==0)&((l>1.e-9)==(L>1.e-9)).all(-1)&((k>1.e-9)==(L>1.e-9)).all(-1)
            fd=(((x-y)/(2.*eps))*h).sum(1)
            err=abs(fd-expected)/(1.+abs(fd)+abs(expected))
            assert stable.sum()>=.95*valid.sum()
            rows.append(dict(group=name,n=n,term=term,epsilon=eps,valid=valid.sum(),fixed=stable.sum(),
                median=np.median(err[stable]),q99=np.quantile(err[stable],.99),maximum=err[stable].max(),
                directional=abs(expected[stable]).mean(),primal=e[valid,6].max(),stationarity=e[valid,5].max(),
                complementarity=e[valid,7].max(),dual=e[valid,8].max(),previous=max(legacy)))
    return rows
def main(out):
    gen=np.random.default_rng(64941)
    A=gen.normal(size=(96,130,48));A[:,:,0]=2.;A=unit(A)
    d=gen.normal(size=(len(A),48))/6.
    rows=check(A,d,"simulated",gen)
    a,b=cases()
    # Use one legal history for each of 192 fitting systems.
    rows+=check(a[:384:2],b[:384:2],"physical",gen)
    strict=[r for r in rows if r["epsilon"]==1.e-6]
    assert max(r["q99"]for r in strict)<2.e-5
    assert max(r["median"]for r in strict)<1.e-6
    export(out/"adjoint.csv",rows)
    result(dict(n=96+192,comparisons=sum(int(r["fixed"])for r in rows),previous=max(r["previous"]for r in rows),
            q99=max(r["q99"]for r in strict),worst=max(r["maximum"]for r in strict)))
def plan():return {"check":Task("mx_wjadjoint.py",files=SOURCES)}
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
