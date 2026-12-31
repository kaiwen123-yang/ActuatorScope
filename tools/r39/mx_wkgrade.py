"""Hold all finite candidates fixed on the diagnostic panel before checking any physical outcome."""
from mx_wkfit import (load,key,F as BASE,records,pins,Task,result,dep,verify,DIR,np,sys,os,json,export,Path)
from wk_execute import S,KINDS,guess
from wa_metrics import comparison
from mx_wkdesign import GRIDS
F=tuple(dict.fromkeys(BASE+S+pins("diag")+("mx_wkgrade.py","wa_metrics.py","mx_wkfit.py")))
def grade(out):
    x,y=records("diag")
    active=x["weight"]>0
    assert active.shape==(144,3,16)
    truth=y["status"];q0=truth[...,2].all(3);severe=truth[...,3].any(3)
    penalty=y["d"]>1.e-7
    values={};choices=[];rows=[]
    average=lambda a:((a*active).sum((1,2))/np.maximum(1,active.sum((1,2))))
    for k in KINDS:
        with np.load(dep(k)/"estimated.npz")as f:q=f["q"];d=f["d"];p=f["p"];s=f["s"]
        B=(p[:,:,:,None,6:]-penalty[...,6:])**2
        score=average(B.mean((-1,-2)))
        mae=average(abs(d[:,:,:,None,1]-y["d"][...,1]).mean(3))*1000.
        select=np.where(active,q,-np.inf).argmax(2)
        i=np.arange(144)[:,None];j=np.arange(3)[None]
        delivered=truth[i,j,select]
        item=dict(motor=score,mae=mae,success=delivered[...,2].all((1,2)).astype(float),
            task=delivered[...,1].all((1,2)).astype(float),high=delivered[...,3].any((1,2)).astype(float))
        if k!="individual":
            item.update(joint=average((s[:,:,:,5]-q0)**2),severe=average((s[:,:,:,6]-severe)**2))
            values[k]=item
        choices.append(dict(method=k,n=144,valid=int(active.any(-1).sum()),complete=int(item["success"].sum()),
          tasks=int(item["task"].sum()),high=int(item["high"].sum()),motor=score.mean(),mae_mN=mae.mean()))
    t=np.array([i for r,i in GRIDS["diag"]]);ids=np.arange(len(t))
    rows,pairs=comparison(values,{"all":ids,"old":ids[t%4<2],"new":ids[t%4>=2]},"joint",65115)
    export(out/"estimates.csv",rows);export(out/"pairs.csv",pairs);export(out/"selections.csv",choices)
    result(dict(n=len(t),candidates=int(active.sum()),histories=int(active.any(2).sum()),modes=len(KINDS)))
def predict(k,out):
    x,_=records("diag",False);nets=load(k)
    q,(d,p,s)=guess(x,x["command"],nets)
    assert np.isfinite(q).all()and np.isfinite(d).all()and np.isfinite(p).all()
    np.savez(out/"estimated.npz",q=q,d=d,p=p,s=s)
    result(dict(k=k,n=len(q)))
def plan():
    q={k:Task("mx_wkgrade.py",(k,),files=F)for k in KINDS}
    q["summary"]=Task("mx_wkgrade.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:predict(sys.argv[1],out)
