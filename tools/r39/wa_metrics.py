"""Independent score units are parents. Each mechanism and measurement is a repeated condition."""
from wa_train import BASE,MODES,SEEDS,DIR,verify,key,predict,load
from wa_fields import np,goals,length
from wa_solver import action,shuffle,geometry
from qx_stats import export
from pathlib import Path
from mx_flow import dep,result,Task
import sys,json,os
SOURCE=BASE+("wa_metrics.py","wa_solver.py","lh_freedom.py","dx_activeqp.cpp","zx_joint.py","qx_stats.py")
def fields(group,sel=slice(None)):
    with np.load(verify(DIR/"wabase"/group)/"input.npz")as t:
        return {k:t[k][sel]for k in t.files}
def independent(P):
    # Exactly the same column-wise empirical distribution, with its latent alignment removed.
    n,g,k,r,d=P.shape
    y=np.stack([shuffle(z)for z in P.reshape(-1,k,r,d)]).reshape(n,g,k,r,d)
    np.testing.assert_allclose(y.mean(2),P.mean(2),atol=1.e-8,rtol=0.)
    return y
def distance(A,B):
    # float64, no differentiability smoothing in evaluation.
    d=(A*A).sum(-1,keepdims=True)+(B*B).sum(-1)[...,None,:]-2.*A@B.swapaxes(-1,-2)
    return np.sqrt(np.maximum(d,0.)).mean((-1,-2))
def energy(A,B):return distance(A,B)-.5*distance(A,A)
def score(P,Y,V):
    n,g,k,r,d=P.shape;assert g==2 and (r,d)==(30,48)
    assert Y.shape[:2]==(n,g)and V.shape==(n,g,16,d)
    avg=lambda a:a.reshape(n,-1).mean(1)
    A=P.astype(float);B=Y.astype(float)
    E=energy(A.reshape(n,g,k,-1),B.reshape(n,g,B.shape[2],-1))/np.sqrt(r)
    rows=energy(A.transpose(0,1,3,2,4),B.transpose(0,1,3,2,4))
    cross=energy((A[:,1]-A[:,0]).reshape(n,k,-1),(B[:,1]-B[:,0]).reshape(n,B.shape[2],-1))/np.sqrt(r)
    p=A@V[:,:,None].swapaxes(-1,-2);q=B@V[:,:,None].swapaxes(-1,-2)
    # The threshold is dimensionless and unrelated to external physical acceptance.
    def brier(x,y):
        return avg((np.mean(x>.02,2,keepdims=True)-(y>.02))**2)
    def maxdiff(x,y):
        return avg(abs(x.max(-2).mean(2)-y.max(-2).mean(2)))
    worst=lambda a:a[:,:,:,6:,:6].max(-2)
    pt,yt=worst(p),worst(q)
    channel=brier(p[:,:,:,6:,:6],q[:,:,:,6:,:6])
    simultaneous=brier(pt,yt)
    error=length(A.mean(2,keepdims=True)-B)
    force=avg(error[...,:2]);rms=avg(error[...,6:18]);peak=avg(error[...,18:])
    mu=lambda v:v.mean(2,keepdims=True)
    # Within-history co-variation of motor responses, measured under the same projected direction.
    def gram(v):
        x=v[:,:,:,6:,:6]
        x=(x-mu(x)).transpose(0,1,4,3,2)
        return x@x.swapaxes(-2,-1)/max(x.shape[-1]-1,1)
    off=np.triu_indices(24,1)
    err=gram(p)-gram(q)
    corr=np.sqrt(avg(err[...,off[0],off[1]]**2))
    return dict(total=avg(E),individual=avg(rows),mechanism=cross,force=force,rms=rms,peak=peak,
                channel_brier=channel,joint_brier=simultaneous,max_mae=maxdiff(p[:,:,:,6:,:6],q[:,:,:,6:,:6]),
                offdiag_rmse=corr,projection_all=brier(p,q))
def splits(k,n):
    t=np.arange(n)
    a={"all":t}
    if k=="dev":a.update(known=t[t%4<2],novel=t[t%4>=2])
    return a
def comparison(metrics,sel,ref="joint",rng_seed=62703):
    rng=np.random.default_rng(rng_seed)
    means=[];pairs=[]
    for group,I in sel.items():
        n=len(I)
        w=rng.multinomial(n,np.full(n,1./n),size=16000)/n
        for k,a in metrics.items():
            means.append(dict(group=group,method=k,n=n,**{f:float(t[I].mean())for f,t in a.items()}))
            if k==ref:continue
            for f in a:
                diff=metrics[ref][f][I]-a[f][I]
                lo,hi=np.quantile(w@diff,[.025,.975])
                pairs.append(dict(group=group,method=ref,reference=k,metric=f,n=n,delta=float(diff.mean()),
                        low=float(lo),high=float(hi),improved=int((diff<-1.e-10).sum()),lost=int((diff>1.e-10).sum())))
    return means,pairs
def suite(d,z):
    field=d["anchor"].astype(float)
    q=z["joint"]
    return {"prior":field[:,:,:1],"mix":field,"mean":q.mean(2,keepdims=True),"shuffled":independent(q),**z}
def slope(P,Y):
    return np.einsum("ngfrd,ngd->ngfr",Y,P)
def directional(V,Y):
    m=slope(V,Y);n=len(m)
    avg=lambda x:x.reshape(n,-1).mean(1)
    nonzero=(length(V)>1.e-9)
    risk=m[...,6:].max(-1)
    ok=(m[...,:2].max(-1)<-1.e-5)&(m[...,2:].max(-1)<=1.e-7)&nonzero[...,None]
    return dict(worst=avg(risk),violations=avg((m[...,6:]>1.e-7).sum(-1)),
        feasible=avg(ok),paired=ok.all((1,2)).astype(float),force=avg(m[...,1]),changed=avg(nonzero))
