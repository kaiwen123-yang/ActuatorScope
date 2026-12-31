"""Control in a measured-pose basis, with active constraints and a scenario dispersion check.
This file has no access to a simulator's private parameters, teacher labels or test outcomes."""
import numpy as np
from zs_basis import basis,matrix
from zk_solve import core,PEAK,DRY
from of_policy import basis as pose_basis
def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):
    v=norm(x)
    return np.divide(x,np.maximum(v[...,None],1.e-12),out=np.zeros_like(x),where=v[...,None]>1.e-10)
def mapping(geo,x,J,kind="state",duration=5,width=1.6):
    assert duration in (0,5)
    s=x["scale"]
    s=s.max()*(s/s.max())**.45
    B=basis();pose=(B.T@x["q"])/B.sum(0)[:,None]
    N,T,_=pose_basis(geo,pose,s)
    # Evaluate task and motor directional sensitivities after projecting each basis knot.
    if kind=="state":
        v=(J.reshape(-1,10,6)*s).copy()
        v=v/np.maximum(np.linalg.norm(v,axis=(1,2),keepdims=True),1.e-10)
        u=np.einsum("atj,tjk->atk",v,N);w=np.einsum("atj,tjk->atk",v,T)
        def energy(a):return np.square(a).mean((0,2))
        # Redistribute leverage toward subspaces with lower relative motor sensitivity.
        mass=(energy(w[6:])+.001)/(energy(u[6:])+.001)
        guide=(energy(u[:2])+.004)/(energy(w[:2])+.004)
        ratio=np.clip(mass**.30*guide**.12,.55,2.1)
    else:
        ratio=np.repeat(dict(equal=1.,posture=2.5,path=.30,no_pose=0.)[kind],10)
    space=s[:,None]*(T+N*ratio[:,None,None])
    t=np.arange(10);H=np.maximum(0.,1.-abs(t[:,None]-t[None,:])/width)
    H[:2,2:]=0.;H[2:,:2]=0.
    H/=H.sum(1,keepdims=True)
    if duration:H[:2]=0.
    R=np.einsum("tij,tk->tikj",space,H).reshape(60,60)
    return R,ratio
def active(G,prob=None):
    use=norm(G)>1.e-9
    if prob is not None:
        use[PEAK]&=(1.-prob[:,0]>.09)
    return use
def program(x,geo,G,prob=None,kind="state",duration=5,mode="pair",beta=.5,weak=1.,width=1.6,bias=.42):
    # Modes differ in the rows used for planning, not in the final nonlinear admissibility test.
    raw=x["response"].astype(float);R,ratio=mapping(geo,x,G,kind,duration,width)
    p=raw@R;q=G@R
    a=unit(q);valid=active(q,prob)
    weights=np.ones(30);weights[[6,12,18,24]]=weak
    mats=[];goals=[]
    def append(v,mask):
        if not mask[:4].all():return False
        u=unit(v)
        mats.append(u[mask]/weights[mask,None]);goals.append(.12*u[0]+.88*u[1])
        return True
    zero=(np.zeros((39,6)),np.zeros(60),ratio,0.)
    if mode in ("pair","physical","legacy","tube","peaks"):
        for j,v in enumerate(p):
            if j==3 and mode=="physical":continue
            if not append(v,active(v)):return zero
    if mode in ("pair","model","tube","peaks"):
        if not append(q,valid):return zero
    if mode=="peaks":
        assert prob is not None
        for j,cost in enumerate(PEAK):
            for t in np.argsort(prob[j,1:])[-2:]:
                if prob[j,t+1]<.035:continue
                g=x["pkgrad"][t,j]@R
                if norm(g)>1.e-9:mats.append(unit(g)[None,:]/weights[cost])
    if mode=="mixed":
        b=.5*unit(p[0])+.5*a
        if not append(b,active(b)):return zero
    A=np.concatenate(mats);goal=np.mean(goals,0)
    span=unit(p)-a[None]
    # For each new row, uncertainty directions are the four estimated model discrepancies.
    # Support of the Euclidean coefficient ball is exact by Cauchy-Schwarz.
    def bounds(z):
        dz=span@z
        n=np.linalg.norm(dz,axis=0)
        risk=a@z+beta*n/np.sqrt(len(span))
        vertex=a+beta*np.einsum("ki,kij->ij",dz,span)/np.maximum(n,1.e-14)[:,None]/np.sqrt(len(span))
        return risk/weights,vertex/weights[:,None]
    for _ in range(9):
        u=core(A,np.zeros(len(A)),goal,bias)
        if not u.any()or np.max(A@u)>=-1.e-10:return zero
        safety=-(A@u).max()
        if mode!="tube":break
        f,j=bounds(u);bad=valid&(f>=-1.e-9)
        if not bad.any():
            safety=min(safety,-f[valid].max())
            break
        A=np.concatenate((A,j[bad]))
    else:return zero
    coeff=R@u
    z=(matrix()@coeff).reshape(39,6)
    c=max(1.,abs(z).max()/.00125)
    assert not z[:duration].any()and np.isfinite(z).all()
    return z/c,coeff/c,ratio,safety
