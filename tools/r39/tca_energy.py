"""Direct second moments for the original sliding-contact motion and the same .8 mrad wire authority."""
from scipy.optimize import minimize
from ya_kin import partial,axes
from yc_solve import T,recheck,project,detached,sim,flags
from tg_input import init,observe,features,sw_sample,plant
import numpy as np
from time import perf_counter
R=.0008
RMS=np.r_[0:4,6:18]
TOPS=np.r_[4,18:30]

def build(w,u,y,past):
    v=partial()(w,basis=axes(),log=True)
    assert abs(v["y"]-y).max()<1.e-10
    h=v["h"];J=v["jac"][:,:15]
    goal=w["args"][4]
    physical=np.column_stack((h[:,0]-goal[:,3],1.e3*(h[:,3:5]-goal[:,:2]),h[:,12:24]))
    index=[(1950,[0]),(1050,[0]),(1950,[1,2]),(1050,[1,2])]+[(1950,[j])for j in range(3,15)]
    Q=[];gap=0.;rms_gap=0.
    for r,(n,fields)in enumerate(index):
        k=RMS[r]
        x=physical[:n,fields].reshape(-1)
        A=J[:n,fields].reshape(-1,48)
        denom=max(y[k],1.e-12)*n
        rms_gap=max(rms_gap,float(abs(np.sqrt((x*x).sum()/n)-y[k])))
        slope=x@A/denom
        gap=max(gap,float(abs(slope-v["G"][k]).max()))
        Q.append((A.T@A)/denom)
    assert rms_gap<1.e-8 and gap<1.e-6,(rms_gap,gap)
    peaks=v["segments"];end=peaks[:,:,:1]
    assert abs(peaks[...,0].max(0)-y[TOPS]).max()<1.e-8
    # Include possible changes of the argmax across 10ms bins. Also check the separate exit peak.
    bins=[(peaks,np.maximum(y[TOPS],past)),(peaks[165:,:1],y[5:6])]
    rows=[]
    for group,held in bins:
        excess=(held[None]-group[:,:,0]).ravel()
        H=group[:,:,1:].reshape(-1,48);n=np.linalg.norm(H,axis=1)
        eligible=(n>1.e-8)&(excess<=R*abs(H).sum(1)+1.e-9)
        rows.append(np.column_stack((H[eligible]/n[eligible,None],np.maximum(0.,excess[eligible])/(n[eligible]*R))))
    return dict(G=v["G"][RMS],Q=np.stack(Q),top=np.concatenate(rows),
           gap=gap,wave_gap=rms_gap,y=v["y"],norms=np.linalg.norm(v["G"][RMS],axis=1))
def normalized(w):
    use=w["norms"]>1.e-8
    assert all(use[:4])
    return w["G"][use]/w["norms"][use,None],R*w["Q"][use]/w["norms"][use,None,None],RMS[use]
def step(worlds,x,fee=.10,learn=False,curved=True,cap=1.):
    a=[];h=[];coef=[];peaks=[]
    priority=np.r_[.16,1.,.08,.08,0.,0.,np.full(12,fee)]
    for w in worlds:
        p,q,i=normalized(w)
        a.append(p);h.append(q);coef.append(priority[i]);peaks.append(w["top"])
    if learn:
        g=x["joint_G"].astype(float)[RMS]
        n=np.linalg.norm(g,axis=1);use=n>1.e-8
        a.append(g[use]/n[use,None]);coef.append(priority[RMS[use]])
        # Borrow only positive-semidefinite curvature, not a second copy of the learned first-order term.
        h.append(np.mean([R*w["Q"]/np.maximum(1.e-8,w["norms"])[:,None,None]for w in worlds],0)[use])
    P=np.vstack(peaks);G=np.vstack(a);power=np.concatenate(coef)
    A=np.vstack((np.column_stack((G,power)),np.column_stack((P[:,:48],np.full(len(P),.25*fee)))))
    b=np.r_[np.zeros(len(G)),P[:,48]]
    H=np.concatenate(h) if curved else np.zeros((len(G),48,48))
    # Linearized peak rows and exact RMS quadratics on the affine waveform model.
    def slack(x):
        u=x[:48]
        gap=b-A@x
        gap[:len(G)]-=.5*((H@u)*u).sum(1)
        return gap
    def jac(x):
        d=-A.copy();d[:len(G),:48]-=H@x[:48]
        return d
    smooth=np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48)
    M=np.eye(48)+.75*smooth.T@smooth
    def cost(x):
        q=.002*M@x[:48]
        return .5*q@x[:48]-x[-1],np.r_[q,-1.]
    t=perf_counter()
    fit=minimize(cost,np.zeros(49),jac=True,bounds=[(-cap,cap)]*48+[(0.,6.)],method="SLSQP",
           constraints=dict(type="ineq",fun=slack,jac=jac),options=dict(maxiter=90,ftol=2.e-8))
    violation=float(max(0.,-slack(fit.x).min()))
    ok=fit.success and violation<=2.e-7 and fit.x[-1]>1.e-7
    a=R*fit.x[:48]if ok else np.zeros(48)
    return a,np.array([ok,fit.status,fit.nit,fit.x[-1],violation,len(P),perf_counter()-t])
def accept(states,past,delta):
    if abs(delta).max()<=1.e-12:return delta*0.,np.zeros(6)
    plan=(T@delta).reshape(39,6)
    assert not plan[:5].any()and abs(plan).max()<=R+1.e-11
    n=0
    for a in (1.,.75,.50,.32,.2,.12,.072,.04,.02,.01,.005):
        passed,v=recheck(states,past,plan*a);n+=1
        if passed:return delta*a,np.array([1.,a,n,-v[0],-v[1],v[2:].max()])
    return delta*0.,np.array([0.,0.,n,0.,0.,0.])
def get(r,i,j,den,model):
    s=sw_sample(r,i);core,nets=model
    a,d,h=observe(s,core[0],core[1][j][0],r,i,den)
    x,v,geo,states,gap=features(a,d,h,core,nets)
    return x,states
def audit(r,i,models):
    x,states=get(r,i,0,2,models)
    worlds=[build(*row,x["past"]) for row in states]
    print("wave",i,[(v["gap"],v["wave_gap"],len(v["top"]))for v in worlds])
    for fee,learn,curved in ((.03,True,True),(.20,False,True),(.20,True,True),(.65,True,True),(.20,True,False)):
        a,m=step(worlds,x,fee,learn,curved)
        b,y=accept(states,x["past"],a)
        print(fee,learn,curved,np.round(m,6),np.round(1.e6*abs(T@b).max(),3),y[:5].round(7))
    plant.robot.cache_clear()
