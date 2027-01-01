"""Trust-region sequential trajectory generation. No target from another real control."""
from vd_world import np,simulate,cost,world_set,PEAK
from vb_signal import geometry,lever
from scipy.optimize import minimize
CAP=.00052
def shape(g,w,base,pred,pose):
    # Recompute the null and task costs on a finite predicted trajectory.
    nodes=w["nodes"]-w["first"];P=np.eye(48);N=np.zeros_like(P);l=np.zeros(48)
    H=np.eye(48);norm=np.maximum(1.e-10,np.linalg.norm(base,axis=1,keepdims=True))
    W=(base/norm).reshape(-1,8,6)
    for j,t in enumerate(nodes):
        q=pred["history"][50*t,24:30]
        J,n=geometry(g,q);scope=slice(6*j,6*j+6)
        N[scope,scope]=n
        # Load metrics and task sensitivity compete in an identical time basis.
        a,b=W[:,j]@n,W[:,j]@(np.eye(6)-n)
        ratio=np.clip(((.001+(b[6:]**2).mean())/(.001+(a[6:]**2).mean()))**.3,.55,2.)
        H[scope,scope]+=n*(1./ratio**2-1.)
        if pose:l[scope]=lever(g,q)*w["inputs"][4][50*t,3]*.5
    if not pose:P-=N
    return H,N,P,l
def proposal(g,world,cur,results,origin,past,pose,trust):
    y,G=zip(*(cost(r,past)for r in results))
    y=np.array(y);G=np.stack(G)
    H,N,P,guide=shape(g,world,G.mean(0),results[0],pose)
    U=G@P
    rad=np.linalg.norm(U,axis=-1)
    use=rad>1.e-7
    U/=np.maximum(1.e-7,rad[...,None])
    d=(U-U.mean(0)).reshape(-1,48);V=d.T@d
    D=np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48)
    H+=.24*D.T@D+3.*48*V/max(np.trace(V),1.e-10)
    # Inequalities at every load realization. Immoveable rows checked nonlinearly.
    A=U[use];b=(np.maximum(0.,origin[:,:30]-y[:,:30])/np.maximum(rad*CAP,1.e-12))[use]
    need=np.broadcast_to(np.r_[.62,1.,.32,.32,.22,.1,np.full(12,.35),np.full(12,.23)],use.shape)
    if not use[:,:2].all():return np.zeros((8,6)),0.,0,0.
    L=np.column_stack((A,need[use]))
    Q=np.vstack((P,-P))
    R=np.column_stack((Q,np.zeros(96)))
    V=world["basis"]
    # For each axis, enforce the remaining displacement at all affected times.
    r=cur/CAP
    bound=[]
    for j in range(8):
        ix=V[:,j]>1.e-10
        bound.append(np.minimum(trust,1.-abs(r[ix]).max(0)))
    bound=np.clip(np.array(bound).ravel(),0.,1.)
    A=np.vstack((L,R));b=np.r_[np.minimum(b,10.),bound,bound]
    f=P@(.27*U[:,0].mean(0)+.73*U[:,1].mean(0)-.10*guide/max(np.linalg.norm(guide),1.e-10))
    def objective(x):
        v=H@x[:-1]
        return .16*x[:-1]@v+x[:-1]@f-2.*x[-1],np.r_[.32*v+f,-2.]
    res=minimize(objective,np.zeros(49),jac=True,method="SLSQP",constraints=dict(type="ineq",fun=lambda x:b-A@x,jac=lambda x:-A),
       options=dict(maxiter=44,ftol=1.e-8))
    ok=res.success and (A@res.x-b).max()<=1.e-6 and res.x[-1]>1.e-7
    d=P@res.x[:-1]if ok else np.zeros(48)
    return CAP*d.reshape(8,6),float(res.x[-1]),int(ok),float(np.linalg.norm(N@d)/max(np.linalg.norm(d),1.e-10))
def search(g,models,initial,past,pose=True,rounds=2):
    start=models[0]["first"];n=64-start
    local=rounds==0
    if local:rounds=1
    assert initial.shape==(n,6)
    z=initial.copy();first=None;diag=[];count=0;best=0.
    for it in range(rounds):
        r=[simulate(w,z,True,True)for w in models];count+=len(r)
        costs=np.stack([cost(q,past)[0]for q in r])
        if first is None:first=costs
        step,margin,ok,ratio=proposal(g,models[0],z,r,first,past,pose,1. if not it else .47)
        dz=models[0]["basis"]@step
        chosen=0.;proposal_z=z
        if ok and local:
            chosen=.36;proposal_z=z+.36*dz
        elif ok:
            for f in (1.,.55,.27,.12,.05,.02):
                cand=z+f*dz
                assert abs(cand).max()<CAP+1.e-9
                y=np.stack([cost(simulate(w,cand),past)[0]for w in models]);count+=len(y)
                e=(y-first).max(0)
                if e[:2].max()>=-1.e-7 or e[2:].max()>1.e-7:continue
                value=-(.25*e[0]+.75*e[1])
                if value>best+1.e-8:
                    best=value;proposal_z=cand;chosen=f
                if chosen:break
        diag.append([ok,margin,chosen,ratio,best,abs(proposal_z-z).max()])
        if not chosen:break
        z=proposal_z
    while len(diag)<rounds:diag.append([0.]*6)
    assert not (z[:5]-initial[:5]).any()
    return z,np.array(diag),count
