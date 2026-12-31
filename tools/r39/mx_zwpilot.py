"""Sign validation within the fitting panel. Keep pilot weights out of subsequent control."""
from mx_zwfit import *
from mx_flow import dep
import json,csv
from qx_stats import export
def grade(v,y):
    truth,act=y
    s=(truth*v[:,:,None,None]).sum(-1)
    fail=(s>0.)&(act>0.)
    force=(s[...,:2]<-1.e-7).all((2,3))
    good=force&~fail.any((2,3))
    a=act.astype(bool)
    return dict(parents=len(v),views=force.size,force=int(force.sum()),direction=int(good.sum()),
        full_pair=int(good.all(1).sum()),joint_fraction=float((~fail)[a].mean()),
        risk=float(fail.sum(-1).mean()),worst=float(np.where(a,s,-1.).max((2,3)).mean()),
        mean_N_direction=float(-s[...,:2].mean()),norm=float(np.linalg.norm(v,axis=-1).mean()))
def pilot(k,out):
    model,s,st=fit(k,53277,None,steps=750,n=216)
    x,y=sample("fit",288,k=="equal")
    f={q:u[216:]for q,u in x.items()}
    y=tuple(t[216:]for t in y)
    w=proposed(f,[(model,s)])
    result(dict(**st,**grade(w["v"],y)))
def plan():
    f=FF+files("fit",288)+("qx_stats.py",)
    jobs={k:Task("mx_zwpilot.py",(k,),files=f,gpu=5000)for k in MODES}
    jobs["summary"]=Task("mx_zwpilot.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":
        rows=[json.loads((dep(m)/"result.json").read_text())for m in MODES]
        export(out/"pilot.csv",rows);result(dict(train=216,eval=72,count=len(rows),steps=4500))
    else:pilot(k,out)
