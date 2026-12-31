"""Check whether pooled action errors are driven by a few large real interventions."""
from mx_zbfield import GRID,tag,DIR,verify,Task,BF
from mx_flow import result
from zb_measure import *
from qx_stats import export
import os
from pathlib import Path
def evaluate(out):
    energy=[];response=[];sign=[];cost=[]
    for r,i in GRID:
        key=tag(r,i)
        pred=np.load(verify(DIR/"zbfield"/key)/"pairs.npz")["pred"]
        y=np.load(verify(DIR/"zbfield"/("run"+key))/"labels.npz")["trace"]
        e=pieces(pred,y,list(range(7)))
        a,_=force_terms(pred,y)
        err=a[:,:,1:,0];q=np.sqrt((y[:,:,:21,15]**2).mean(-1));q=q[:,1:]-q[:,:1]
        z=np.sqrt((pred[:,:,:21,15]**2).mean(-1));z=z[:,1:]-z[:,:1]
        truth=q[None]
        energy.append(e)
        cost.append(np.mean(err**2,(1,2)))
        response.append(np.mean((z[:,None]-truth)**2,(1,2)))
        sign.append(((z[:,None]<-1.e-7)==(truth< -1.e-7)).mean((1,2)))
    energy=np.stack(energy)
    series={"force_delta_N":energy[:,:,0,3],"command_delta_mrad":energy[:,:,3,3],"motor_delta_A":energy[:,:,1,3],
       "torque_delta_Nm":energy[:,:,2,3],"slide_mse_N2":np.stack(cost),"slide_rms_N":np.stack(response)}
    ratio=np.stack(sign)
    profiles=[];pair=[];collapses=[]
    rng=np.random.default_rng(57807)
    for group,ix in (("all",np.arange(144)),("known",np.flatnonzero(np.arange(144)%4<2)),("new",np.flatnonzero(np.arange(144)%4>=2))):
        n=len(ix)
        W=np.hstack([rng.multinomial(n//2,np.full(n//2,2./n),size=16000)for j in range(2)])/n
        for metric,v in series.items():
            E=v[ix];value=np.sqrt(E);pooled=np.sqrt(E.mean(0))
            per=np.sqrt((E.sum(0)[None]-E).clip(0.)/(n-1))
            for j,m in enumerate(MODELS):
                top=int(E[:,j].argmax());r,i=GRID[ix[top]]
                profiles.append(dict(group=group,metric=metric,method=m,parents=n,parent_mean=value[:,j].mean(),
                    median=np.median(value[:,j]),pooled=pooled[j],top_root=r,top_id=i,largest_share=E[top,j]/max(1.e-25,E[:,j].sum()),
                    pooled_without_max=per[top,j],correct_slide_sign=ratio[ix,j].mean()if metric=="slide_rms_N"else ""))
            for a,b in (("coupled","physical"),("coupled","tangent"),("coupled","recurrent"),("transfer","coupled"),("transfer","tangent")):
                j,k=MODELS.index(a),MODELS.index(b)
                boot=np.sqrt(W@E[:,j])-np.sqrt(W@E[:,k])
                d=value[:,j]-value[:,k];t=W@d
                change=per[:,j]-per[:,k]
                pair.append(dict(group=group,metric=metric,test=a,ref=b,parents=n,
                   pooled=pooled[j]-pooled[k],lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                   mean=d.mean(),mean_lo=np.quantile(t,.025),mean_hi=np.quantile(t,.975),
                   without_one_min=change.min(),without_one_max=change.max(),
                   better=int((d< -1.e-10).sum()),worse=int((d>1.e-10).sum())))
        for j,model in enumerate(MODELS):
            for h,(label,_,_)in enumerate(UNITS):
                S=energy[ix,j,h,:];top=S[:,0].sum();shared=S[:,1].sum()
                q=(W@S[:,1])/(W@S[:,0])
                collapses.append(dict(group=group,method=model,unit=label,n=n,
                pooled=shared/top,lo=np.quantile(q,.025),hi=np.quantile(q,.975),
                median=np.median(S[:,1]/S[:,0].clip(1.e-24))))
    export(out/"parents.csv",profiles);export(out/"paired.csv",pair);export(out/"share.csv",collapses)
    result(dict(n=144,replicates=16000))
def plan():
    f=BF+("mx_zbfield.py",DIR/"zbfield/summary/done.json",*tuple(
         DIR/"zbfield"/(h+tag(r,i))/"done.json"for r,i in GRID for h in ("","run")))
    return {"summary":Task("mx_zbrobust.py",files=f)}
if __name__=="__main__":evaluate(Path(os.environ["MX_OUT"]))
