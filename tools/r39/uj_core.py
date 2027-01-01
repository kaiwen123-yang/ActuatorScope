"""Rolling bounded SQP around the synchronized wire; separate histories for real and shadow controllers."""
from vi_direct import model,simulate,evaluate,cost,shape,cmdmaps,T,Shadow,sense,init_world,report
from ub_roll import observer,virtual,infer,compressed
from ue_budget import history,limits
import numpy as np
from scipy.optimize import minimize
def anchor(a,s,m,w,net,signals,clean,hold,live):
    free=infer(np.stack(signals)[None],net)[0][0]
    current=infer(np.stack(live)[None],net)[0][0]
    H,P=history(current);K,Q=history(free)
    actor=observer(s,m,w,clean,hold)
    u,v=virtual(actor,free[-1],np.zeros((31,6)))
    raw,_=model(a.base,32,signals,net)
    W,_=model(a.live,32,live,net)
    base=[simulate(z,trace=True)["history"][::50,6:12].copy()for z in raw]
    cases=[]
    for t,x,y in zip(base,raw,W):
        U=u+t-base[0]
        q=evaluate(x,U,np.zeros_like(U),False)
        N=cost(q,Q)[0][:30]
        cases.append((U,y,dict(used=H,free=K,past=P,freepeak=Q,natural=N)))
    return cases
def rows(cases,g,alpha):
    u=(T@alpha).reshape(39,6)[8:]
    y=[];G=[];debt=[]
    for h,(wire,w,p)in enumerate(cases):
        q=evaluate(w,wire,u,True)
        if not h:center=q
        cost0,J=cost(q,p["past"])
        y.append(cost0);G.append(J)
        debt.append(limits(p,cost0[:30],True))
    Y=np.stack(y);G=np.stack(G);limit=np.stack([v[0]for v in debt])
    power=np.array([v[1:]for v in debt]);H,N,_,L=shape(g,cases[0][1],G.mean(0),center,True)
    return Y,G,limit,H,L,power
def update(cases,alpha,values,double):
    old,G,limit,H,L,owed=values
    magnitude=float(abs(T@alpha).max())
    if magnitude<=1.e-10:return alpha,np.zeros(9)
    # All corrections vanish through the first three time coefficients.
    move=magnitude*.22
    sigma=np.maximum(np.linalg.norm(G,axis=-1)*move,1.e-6)
    budget=limit if double else old[:,:30]
    current=np.clip((old[:,:30]-budget)/sigma,0.,5.)
    A=G*move/sigma[...,None];A=A[:,:,18:];X=H[18:,18:].copy()
    discord=(A-A.mean(0)).reshape(-1,30)
    X+=30.*discord.T@discord/max(1.e-7,float((discord*discord).sum()))
    weight=np.ones(30);weight[[6,12,18,24]]=1.8
    def fun(z):
        change=A@z
        task=(.20*change[:,0]+.80*change[:,1]).mean()
        risk=np.maximum(0.,change+current)
        v=X@z;value=.28*z@v+task+.27*(risk**2*weight).sum()-.018*L[18:]@z
        gradient=.56*v+(.2*A[:,0]+.8*A[:,1]).mean(0)+.54*np.einsum("sr,sri->i",risk*weight,A)-.018*L[18:]
        return value,gradient
    # A linearized reserve on every scenario and every movable cost, with zero feasible.
    active=np.linalg.norm(A,axis=-1)>1.e-5
    M=A[active]
    rhs=np.zeros(len(M))
    coef=abs(alpha).max()
    lo=np.maximum(-1.,(-coef-alpha[18:])/move);hi=np.minimum(1.,(coef-alpha[18:])/move)
    u=T[:,18:]*move/magnitude
    original=(T@alpha)/magnitude
    keep=(abs(u).max(1)>0)&(abs(original)>.74)
    U=np.sign(original[keep,None])*u[keep];b=1.-abs(original[keep])
    M=np.vstack((M,U));rhs=np.r_[rhs,np.maximum(0.,b)]
    r=minimize(fun,np.zeros(30),jac=True,bounds=list(zip(lo,hi)),method="SLSQP",constraints={"type":"ineq",
        "fun":lambda x:rhs-M@x,"jac":lambda x:-M},options=dict(ftol=1.e-8,maxiter=120))
    ok=r.success and (M@r.x-rhs).max()<1.e-6 and abs(r.x).max()>1.e-6
    chosen=alpha;degree=0.;val=0.;norm=0.
    def penalty(q):
        excess=np.maximum(0.,q[:,:30]-budget-1.e-7)/sigma
        return float((excess*weight).max()+.04*(excess*weight).sum())
    p0=penalty(old)
    if ok:
        for f in (1.,.50,.20,.08):
            b=alpha+np.r_[np.zeros(18),r.x*move*f]
            z=(T@b).reshape(39,6)
            if abs(z).max()>magnitude+1.e-10:continue
            y=np.stack([cost(evaluate(w,wire,z[8:],False),p["past"])[0]for wire,w,p in cases])
            gain=(old[:,:2]-y[:,:2]).min(0)
            if gain.min()<=1.e-7 or (y[:,2:]-old[:,2:]).max()>1.e-7 or penalty(y)>p0+1.e-7:continue
            val=float(gain[1]);chosen=b;degree=f;norm=penalty(y);break
    return chosen,np.array([int(r.success),int(ok),degree,val,p0,norm,abs(T@(chosen-alpha)).max(),
        (owed.sum(1)>0).any(),(current>1.e-7).any()])
def prepare(s,r,i,m,w,net,den,rep,alpha,M,R,both=True):
    z,H=cmdmaps(alpha,M);a=Shadow(s,m,w,0,z,H,R);live=[];shadow=[];obs=[];past=[];issued=[]
    env=init_world(s,r,i,den,rep)
    try:
        for k in range(33):
            y=env.sensed(k);j=k-25;clean=y
            if j>=6:clean=y-(H[j]+R[j,:,:6*j]@a.residual[:6*j])
            u,v,_,_=a.step(k,y);issued.append(u);obs.append(clean.copy());past.append(v)
            live.append(sense(a.live,k,y,u));shadow.append(sense(a.base,k,clean,v))
            if k<32:env.advance(k,u)
        cases=anchor(a,s,m,w,net,shadow,obs,past,live)
        q=rows(cases,a.base.geom,alpha)
        variants=[update(cases,alpha,q,k)for k in ((False,True)if both else (True,))]
        return np.stack([x[0]for x in variants]),np.stack([x[1]for x in variants]),np.stack(issued)
    finally:env.reset_parameters()
def apply(s,r,i,m,w,den,rep,alpha,beta,M,R):
    z,H=cmdmaps(alpha,M);new,future=cmdmaps(beta,M)
    assert abs(new[:13]-z[:13]).max()<1.e-12 and abs(future[:14]-H[:14]).max()<1.e-8
    assert abs(new).max()<=abs(z).max()+1.e-10
    a=Shadow(s,m,w,0,z,H,R);env=init_world(s,r,i,den,rep)
    cmd=[];logs=[];flags=[];signals=[]
    try:
        for k in range(64):
            y=env.sensed(k);u,b,q,hit=a.step(k,y)
            if k==32:a.v,a.H=new,future
            cmd.append(u);signals.append(q);flags.append(hit);logs.append(env.advance(k,u))
    finally:env.reset_parameters()
    assert a.bounds<=a.size+1.e-9 and a.frozen==0.
    return report(a.live,logs,signals,flags,cmd)[0],np.stack(cmd)
