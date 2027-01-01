"""Two estimated references, with explicit cumulative energy and peak ledgers. No actual future allowed."""
from ub_roll import *
from vd_world import PEAK,cost,simulate
from vd_plan import shape
from scipy.optimize import minimize
from mx_ucnet import encode,predict,NORM
from vb_signal import amend
from mx_yadirect import bound
from zk_io import snapshot
def motion(a,v,k,z,stop):
    r=a.ref;obj=ResponseArm(r["q"],a.coef,a.j,True)
    obj.restore(a.obs.filter.obs.device.o.state());obj.fn=predicted_contact();obj.sub=2
    obj.x[:30]+=v[11:41];obj.x[32:44]+=v[41:53]
    obj.args[0][30:36]*=np.clip(1.+v[:6],.55,1.55)
    mat=surface(a,dict(nominal=r["nominal"]),v);e=environments(mat[:4],50)
    obj.step(a.ctrl.pi.last,e)
    ys=[]
    for j in range(k+1,stop):
        amend(a,a.ctrl.pi.last,z[j])
        y=obj.x[OBS].copy();ys.append(y);obj.step(a.step(j,y)[0],e)
    return np.stack(ys)
def history(y):
    # Each entry estimates the cost inside one committed 50 ms interval.
    h=np.maximum(y[:,79:91],0.)
    p=np.maximum(np.maximum(y[:,67:79],h),0.)
    return (h*h).sum(0),np.r_[np.maximum(0.,y[:,66]).max(),p.max(0)]
def ledgers(s,m,w,wire,packets,x,tape,net):
    assert len(x)==len(wire)==len(packets)==33
    Y=infer(np.stack(x)[None],net)[0][0]
    make=lambda:observer(s,m,w,packets[:30],wire[:30])
    old=motion(make(),Y[29],29,tape,33);quiet=motion(make(),Y[29],29,tape*0.,33)
    a=make();z=x[:30].copy()
    for t in range(30,33):
        obs=packets[t]-(old[t-30]-quiet[t-30])
        u=a.step(t,obs)[0];z.append(sense(a,t,obs,u))
    Z=infer(np.stack(z)[None],net)[0][0]
    np.testing.assert_allclose(Y[:30],Z[:30],atol=1.e-6,rtol=1.e-6)
    H,P=history(Y);K,Q=history(Z)
    u,v=virtual(a,Z[-1],np.zeros((31,6)))
    natural=compressed(v,a.ref["request"],Q)
    return dict(used=H,free=K,past=P,freepeak=Q,natural=natural,signal=float(np.linalg.norm(old-quiet)))
def limits(ledger,old,dual):
    a=old.copy()
    if not dual:return a,0,0
    b=ledger["natural"];sq=b[6:18]**2+(ledger["free"]-ledger["used"])/31.
    a[6:18]=np.minimum(old[6:18],np.sqrt(np.maximum(0.,sq)))
    a[18:30]=np.minimum(old[18:30],b[18:30])
    return a,int((sq<0).sum()),int((ledger["past"][1:]>a[18:]+1.e-7).sum())
def direction(g,W,r,old,orig,cap):
    G=np.stack([v["g"]for v in r])
    H,_,_,guide=shape(g,W[0],G.mean(0),r[0],True)
    scale=NORM+.001*abs(orig)
    # Forecast increments about the estimated old motion. Penalize worst and average excess.
    U=G*.00022/scale[None,:,None]
    d=np.clip((orig-cap)/scale,0.,8.)
    H+=.24*np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48).T@np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48)
    N=U/np.maximum(np.linalg.norm(U,axis=-1,keepdims=True),1.e-5)
    drift=(N-N.mean(0)).reshape(-1,48)
    H+=48.*(drift.T@drift)/max(1.,np.sum(drift**2))
    bias=.2*N[:,0].mean(0)+.8*N[:,1].mean(0)-.055*guide/max(1.e-7,np.linalg.norm(guide))
    def fn(x):
        risk=U@x+d;costs=np.maximum(risk,0.)
        v=H@x
        y=.20*x@v+bias@x+.25*(costs**2).sum()/len(W)
        grad=.4*v+bias+.5*np.einsum("mr,mrd->d",costs,U)/len(W)
        return y,grad
    B=W[0]["basis"];bounds=[]
    for j in range(8):
        a=old[B[:,j]>1.e-9]
        bounds.extend(zip(np.maximum(-1.,(-CAP-a.min(0))/.00022),np.minimum(1.,(CAP-a.max(0))/.00022)))
    bounds=[(min(l,0.),max(u,0.))for l,u in bounds]
    p=minimize(fn,np.zeros(48),jac=True,bounds=bounds,method="L-BFGS-B",options=dict(maxiter=48,ftol=1.e-10))
    assert np.isfinite(p.x).all()
    return B@p.x.reshape(8,6)*.00022,int(p.success)
def candidates2(g,W,past,old,ledger,anchor):
    selected,menu,n=candidates(g,W,past,old)
    y=[simulate(w,old,True,True)for w in W]
    stats=[]
    for double in (False,True):
        limit,_,_=limits(ledger,anchor,double)
        dz,ok=direction(g,W,y,old,anchor,limit)
        stats.append(ok)
        for factor in (1.,.4):
            z=old+factor*dz
            assert abs(z).max()<=CAP+1.e-9 and np.array_equal(old[:5],z[:5])
            if all(abs(z-v).max()>1.e-10 for _,v,_ in menu):menu.append(("double"if double else"single",z,0))
    return menu,np.array(stats)
NAMES=("late","rolling","native","learned_selected","old_only","dual","strict","expanded","reserve","direction_only")
def select(ledger,z,high,pred,uv,usim,info,state,models,roles):
    # Only the old trajectory and predicted increments. The statistical model has no real targets here.
    base=high[0];n=len(z)
    pair=lambda a:np.stack([np.broadcast_to(a[0],a.shape),a],1)
    X,S=encode(pair(high),pair(pred),pair(usim),pair(uv),pair(z),
        np.broadcast_to(info,(n,len(info))),np.broadcast_to(state,(n,len(state))))
    nn={k:predict(data,X,S)for k,data in models.items()}
    selected=next((j for j,a in enumerate(roles)if a=="selected"),0)
    idx=[0,selected];audit=[]
    for k in NAMES[2:]:
        double=k not in ("old_only","direction_only");cap,negative,frozen=limits(ledger,base,double)
        scale=NORM+.001*abs(base)
        model={"expanded":"extended","learned_selected":"selected"}.get(k,"mixed")
        d=high-base
        if k!="native":d=.7*d+.3*nn[model]["delta"]
        d[0]=0.
        estimate=np.maximum(0.,base+d)
        estimate[:,PEAK]=np.maximum(estimate[:,PEAK],ledger["past"])
        debt=np.maximum(0.,(estimate-cap-1.e-7)/scale)
        harm=debt[:,6:]
        score=.22*d[:,0]*1000.+.78*d[:,1]*1000.+.55*debt[:,2:6].sum(1)+.65*harm.max(1)+.4*harm.mean(1)
        if k=="direction_only":
            score[np.array([r=="double"for r in roles])]=np.inf
        if k=="reserve":
            score+=4.*(harm.max(1)+harm.mean(1))
            score[(harm.max(1)>harm[0].max()+.10)|(debt[:,2:6].max(1)>debt[0,2:6].max()+.10)]=np.inf
        if k=="strict":
            ok=(estimate[:,6:]<=cap[6:]+1.e-7).all(1)&(d[:,:2].max(1)<-1.e-7)&(d[:,2:6].max(1)<=1.e-7)
            if negative or frozen:ok[:]=False
            ok[0]=True;score[~ok]=np.inf
        else:
            score[(d[:,0]>.0003)|(d[:,1]>1.e-7)]=np.inf
        best=int(np.argmin(score));best=best if score[best]<score[0]-1.e-6 else 0
        idx.append(best);audit.append([negative,frozen,score[0],score[best],harm[0].max(),harm[best].max()])
    return np.array(idx),np.array(audit)
