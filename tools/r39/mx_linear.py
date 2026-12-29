"""Linearized electromechanics at a legal initial pose; estimator has no load oracle.

State offset order: rotor (6), rotor speed, joint, joint speed, current, axial force.
SI throughout. Controls are joint references relative to the initial pose.
"""
from mx_tasks import *
from scipy.linalg import expm

OBS=np.r_[12:18,24:30]
DYN=np.r_[0:12,18:24]
I6=np.eye(6)
diag=np.diag

def assemble(g):
    q=g.q0
    M,b,_,J,_=g.terms(q)
    h=1.e-5
    G=np.stack([(g.terms(q+u)[1]-g.terms(q-u)[1])/(2*h) for u in h*I6],axis=1)
    # The 12 zero-derivative channels are constant joint references and external moments.
    A=np.zeros((42,42))
    A[:6,6:12]=I6
    A[12:18,18:24]=I6
    T=np.hstack([diag(plant.K),diag(plant.D),-diag(plant.K),-diag(plant.D),np.zeros((6,18))])
    A[6:12]=-T
    A[6:12,6:12]-=diag(plant.BA)
    A[6:12,24:30]=diag(plant.KT)
    A[6:12]/=plant.JROT[:,None]
    A[18:24]=T
    A[18:24,12:18]-=G
    A[18:24,18:24]-=diag(g.model.dof_damping)
    A[18:24,36:42]=I6
    A[18:24]=np.linalg.solve(M,A[18:24])
    A[24:30,:6]=-diag(plant.RATE*plant.KP/plant.KT)
    A[24:30,6:12]=-diag(plant.RATE*plant.KD/plant.KT+plant.BETA)
    A[24:30,24:30]=-diag(plant.RATE)
    A[24:30,30:36]=diag(plant.RATE*plant.KP/plant.KT)
    step=expm(.05*A)[:30]
    Bnew=np.zeros((30,6))
    for delay in np.unique(plant.DELAY_MS):
        mask=plant.DELAY_MS==delay
        Bnew[:,mask]=expm((50-delay)*.001*A)[:30,30:36][:,mask]
    Bold=step[:,30:36]-Bnew
    return step[:,:30],Bnew,Bold,step[:,36:],J

def state_matrices(sys,axis,process=1.5):
    A,B,C,U,J=sys
    E=U@(J.T@axis)
    trans=np.zeros((31,31))
    trans[:30,:30]=A;trans[:30,30]=E;trans[30,30]=1.
    # One static gain per pose. These are model uncertainty scales; not measured sensor specs.
    R=diag(np.repeat([.0003,.045],6)**2)
    Q=np.repeat([.0004,.025,.00035,.035,.052],6)
    D=np.r_[.55*E,1.]
    Q=diag(np.r_[Q**2,0.])+process**2*np.outer(D,D)
    V=np.zeros((31,31))
    for _ in range(48):
        P=trans@V@trans.T+Q
        L=np.linalg.solve(P[OBS][:,OBS]+R,P[OBS]).T
        V=P-L@P[OBS]
        V=(V+V.T)*.5
    assert np.isfinite(L).all() and np.linalg.eigvalsh(V).min()>-1.e-9
    return np.c_[A,B,C,E],L

def filter_history(q,i,u,g0,matrix,L):
    """All rows are pre-command. The first row is initial equilibrium, prior external force zero."""
    n,length=q.shape[:2]
    x=np.zeros((n,31))
    prior=np.zeros_like(x)
    y=np.concatenate([q,i-g0/plant.KT],axis=-1)
    state=[];innov=[]
    for t in range(length):
        r=y[:,t]-prior[:,OBS]
        x=prior+r@L.T
        state.append(x);innov.append(r)
        if t+1<length:
            f=np.concatenate([x[:,:30],u[:,t],u[:,max(t-1,0)] if t else np.zeros((n,6)),x[:,30:]],1)
            prior=np.column_stack([f@matrix.T,x[:,30]])
    return np.stack(state,1),np.stack(innov,1)

def tau_read(x,g0):
    return g0+plant.K*(x[...,:6]-x[...,12:18])+plant.D*(x[...,6:12]-x[...,18:24])

def axial_weight(q,v,tau,mass):
    """Teacher only. Project the rigid sphere's net generalized load onto vertical action.
    Includes rotation/inertia; the orthogonal component need not vanish.
    """
    nominal=plant.robot(0.)
    full=plant.robot(float(mass))
    ndata=mj.MjData(nominal); fdata=mj.MjData(full)
    F=[];orth=[]
    for pos,vel,trq in zip(q,v,tau):
        M,h,passive,J,_=plant.terms(nominal,ndata,pos,vel)
        M1,h1,p1,_,_=plant.terms(full,fdata,pos,vel)
        acc=np.linalg.solve(M1,trq+p1-h1)
        ext=M@acc+h-passive-trq
        vext=(ext@J[2])/(J[2]@J[2]+1.e-12)
        F.append(vext)
        orth.append(np.linalg.norm(ext-J[2]*vext))
    return np.array(F),np.array(orth)

def audit(seed=3991900,n=24):
    rows=[]
    for i in range(n):
        q,_,d=plant.sample(seed,i)
        g=Geometry(q);model=Arm(q,np.zeros((2,6)),sub=4)
        mat,L=state_matrices(assemble(g),Z)
        rng=np.random.default_rng([seed,i])
        u=rng.uniform(-1,1,(5,6))
        err=[]
        for mag in (1.e-3,1.e-4):
            x=np.zeros(30);u0=np.zeros(6)
            model=Arm(q,np.zeros((2,6)),sub=4)
            dif=[]
            for uk in u*mag:
                model.step(q+uk,env_for(0,50))
                x=mat@np.r_[x,uk,u0,0.]
                u0=uk
                dif.append(x[12:18]+q-model.x[12:18])
            err.append(np.max(abs(np.array(dif))))
        assert err[1]<1.e-6 and err[1]<err[0],err
        # A late measurement cannot change an already updated state.
        X=np.tile(g.g0/plant.KT,(1,5,1));a=u[None]*.001
        on=filter_history(a,X,a,g.g0,mat,L)
        X[:,3:]+=2.
        late=filter_history(a,X,a,g.g0,mat,L)
        for v,w in zip(on,late):np.testing.assert_array_equal(v[:,:3],w[:,:3])
        rows.append(err)
    return np.max(rows,0).tolist()
