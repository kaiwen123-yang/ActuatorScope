"""Mechanism and noise alignment, conditional on the full-window peak still being actionable."""
from zs_read import *
from qx_stats import export
from pathlib import Path
import os
SETS={"task":np.arange(4),"Irms":np.arange(6,12),"Trms":np.arange(12,18),
       "Ipeak":np.arange(18,24),"Tpeak":np.arange(24,30),"Fpeak":[4]}
def quality(x,t,n):
    y=t["G"];bend=t["curvature"];rows=[]
    a=x["response"]
    for mode,z,v in (("physical",a[:,:,0,None],y),("tangent",a[:,:,3,None],y),
                 ("other_future",y[:,:,:1],y[:,:,1:]),("other_mechanism",y[:,:1],y[:,1:])):
        for name,k in SETS.items():
            f=z[...,k,:];g=v[...,k,:];cos,p,q=alignment(f,g);both=p&q
            assert np.isfinite(cos).all()
            med=lambda x:float(np.median(x))if x.size else ""
            rows.append(dict(parents=n,box=name,model=mode,total=q.size,affected=int(q.sum()),
                  missed=int((q&~p).sum()),extra=int((~q&p).sum()),overlap=int(both.sum()),
                  negative=int(((cos<0.)&both).sum()),median=med(cos[both]),p10=float(np.quantile(cos[both],.1))if both.any()else "",
                  median_even_odd=med(np.linalg.norm(bend[...,k,:],axis=-1)/np.maximum(1.e-10,np.linalg.norm(y[...,k,:],axis=-1)))))
    # Every measurement whose past strictly dominates its suffix is assigned the single category -1.
    true=clocks(t["hold"],t["level"][...,PEAK])
    physical=clocks(x["ref"],x["base"][:,:,0,PEAK])
    net=clocks(x["corrected"],x["base"][:,:,3,PEAK])
    outcomes=[]
    for name,z,u in (("physical",physical[:,:,None],true),("tangent",net[:,:,None],true),
               ("other_future",true[:,:,:1],true[:,:,1:])):
        for j in range(13):
            g=u[...,j];p=z[...,j];active=(g>=0)&(p>=0)
            outcomes.append(dict(model=name,channel=("pressure"if not j else ("I"if j<=6 else "T")+str(1+(j-1)%6)),
               parents=n,total=g.size,past=int((g<0).sum()),missed=int(((g>=0)&(p<0)).sum()),
               false=int(((g<0)&(p>=0)).sum()),both=int(active.sum()),same=int(((g==p)&active).sum()),
               close=int(((abs(g-p)<=1)&active).sum())))
    return rows,outcomes
def main(out):
    x,y=dataset("fit",36);r,q=quality(x,y,36)
    export(out/"cos.csv",r);export(out/"peaks.csv",q)
    result(dict(parents=36,calls=36*484,diagnostic="training subset only"))
def plan():return {"score":Task("mx_zsdiag.py",files=READ+("qx_stats.py",)+files("fit",36))}
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
