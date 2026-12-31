"""Independent NumPy, packet-by-packet check of the frozen reversal schedules and cost readout.
No late measurement enters the first reversal command, even when evaluated offline."""
from wc_execute import ROOTS,N,STEP,REPS,tag,PRE
from wb_envelope import K,NOISE
from mx_flow import DIR,verify
import numpy as np,time
from scipy.special import expit
VARIABLES=("nominal","inertia_95","inertia_105","load_95","load_105")
TESTS=tuple((name,float(s),j,d)for name,j,d in zip(VARIABLES,(1.,.95,1.05,1.,1.),(1.,1.,1.,.95,1.05))for s in (0,1))+tuple(("mixed",s,1.,1.)for s in (.25,.50,.75))
POLICIES=("old","direct","active","direct_blind","active_blind")
def readpack(signal,weights,offset,loss0,loss1,allowed,commands):
    # All arguments except signal are precomputed without knowledge of the true mechanism.
    l=float(signal@weights)+offset
    p=expit(l)
    a=np.where(allowed,(1.-p)*loss0+p*loss1,np.inf)
    i=int(a.argmin())
    return i,commands[i].copy()
def table(d):
    J,g,b,D,v=d["setting"].T
    x=d["mean"].reshape(len(J),2,2,8)
    w=(x[:,:,1]-x[:,:,0])/np.tile(NOISE**2,4)
    h=-(x.mean(2)*w).sum(2)
    y=d["forecast"][...,:2]
    A,B=y[:,:,0,:,0],y[:,:,1,:,0]
    mask=d["valid"]
    tail=np.arange(2,13)
    desired=v[:,None]*.08-.145*np.minimum(tail[None]/8.,1.)
    trend=(.01+b/g)[:,None]*np.where(tail<=8,-.145/.16,0.)
    command=desired[:,None]+trend[:,None]+(D/g)[:,None,None]*K[None,:,(tail>8).astype(int)]
    return w,h,A,B,mask,command
def stepper(settings,steps,tests):
    J,G,B,D,v0=[a[:,None,None]for a in settings.T]
    i=np.array([q[2]for q in tests]);load=np.array([q[3]for q in tests]);law=np.array([q[1]for q in tests])
    values=(J*i,G,B,D*load,law)
    shape=(len(settings),len(POLICIES),len(tests))
    init=[np.zeros(shape),np.broadcast_to(v0,shape),np.broadcast_to(D*load+.04*v0,shape)]
    def step(x,u):
        inertia,Kp,damping,drag,kind=values
        q,v,c=x;h=.02/steps;ss=0.;peak=0.
        def f(a,b,z):
            request=np.clip(Kp*(u-a)-damping*b,-2.4,2.4)
            val=drag*((1.-kind)+kind*np.clip(b/.12,-1.,1.))
            return b,(z-val-.04*b)/inertia,(request-z)/.006
        for _ in range(steps):
            a,b,e=f(q,v,c)
            v1=v+.5*h*b;c1=c+.5*h*e
            dq,dv,dc=f(q+.5*h*a,v1,c1)
            ss+=c1*c1/steps;peak=np.maximum(peak,abs(c))
            q=q+h*dq;v=v+h*dv;c=c+h*dc
        return (q,v,c),ss,np.maximum(peak,abs(c))
    return init,step
def simulate(d,epsilon,steps=160,tests=TESTS,clock=False):
    N=len(d["setting"]);C=len(tests)
    J,G,B,D,v0=[a[:,None,None]for a in d["setting"].T]
    access=np.column_stack((d["incumbent"][:,0],d["choice"],d["choice"]))
    pre=PRE[access];wg,offset,A,Bcost,valid,commands=table(d)
    prefix=[];times=[];state,step=stepper(d["setting"],steps,tests)
    records=[];peak=energy=error=0.
    score=np.full((N,len(POLICIES),C),-1,dtype=int)
    score[:,0]=d["incumbent"][:,1,None]
    score[:,3:]=np.where(valid,(A+Bcost)*.5,np.inf).argmin(-1)[...,None]
    for t in range(1,17):
        if t<=4:
            target=v0*.02*t
            u=pre[:,:,t-1,None]*(v0*(t-.5)*.02+B*v0/G)+(D+.04*v0)/G
        elif t==5:
            # This input is already fixed before the observation made at 80 ms is usable.
            target=v0*.08-.145/8.
            u=target-(.01+B/G)*(.145/.16)+D/G*pre[:,:,4,None]
            assert np.array_equal(u[:,1:3],u[:,3:])
        else:
            target=v0*.08-.145*min((t-4)/8.,1.)
            u=commands[np.arange(N)[:,None,None],score,t-6]
            if t==6:np.testing.assert_array_equal(u[:,1:3],selected)
        records.append(np.broadcast_to(u,score.shape))
        state,ss,mx=step(state,u)
        error+=(state[0]-target)**2;peak=np.maximum(peak,mx);energy+=ss
        if t<=4:prefix.append(np.stack((state[0],state[2]),-1))
        if t==4:
            measured=np.stack(prefix,-2)+epsilon[:,None]*NOISE
            sig=measured[:,1:3].reshape(N,2,C,8)
            ll=(sig*wg[:,:,None]).sum(-1)+offset[:,:,None]
            p=expit(ll[...,None])
            score[:,1:3]=np.where(valid[:,:,None],(1.-p)*A[:,:,None]+p*Bcost[:,:,None],np.inf).argmin(-1)
            selected=commands[np.arange(N)[:,None,None],score[:,1:3],0]
            if clock:
                # Batch processing above is only a numerical comparator. Each measured call is scalar.
                for j in range(N):
                    for h in (0,1):
                        args=(wg[j,h],offset[j,h],A[j,h],Bcost[j,h],valid[j,h],commands[j])
                        for m in (0,1):
                            x=sig[j,h,m]
                            start=time.perf_counter_ns();r,packet=readpack(x,*args)
                            times.append((time.perf_counter_ns()-start)*1.e-6)
                            assert r==score[j,h+1,m]and packet[0]==selected[j,h,m]
            assert np.take_along_axis(valid,score[:,1:3],2).all()
    assert np.all(score>=0)
    wire=np.stack(records,-1)
    np.testing.assert_array_equal(wire[:,1:3,:,:5],wire[:,3:,:,:5])
    vals=np.stack((1000.*np.sqrt(error/16.),np.sqrt(energy/16.),peak),-1)
    assert np.isfinite(vals).all()
    return vals,score,np.array(times)
def measured(root,start):
    graph=("wcfirst","wcsecond")[ROOTS.index(root)]
    path=verify(DIR/graph/tag(start))
    d=dict(np.load(path/"policies.npz"))
    old=np.load(path/"estimates.npz")["first"][:,0,1]
    # Identical first noise for all compared policies, independent streams for the three interpolated laws.
    e=np.random.default_rng([root,start,62807]).normal(size=(STEP,2,REPS,4,2))[:,:,0]
    extra=np.random.default_rng([root,start,62833]).normal(size=(STEP,3,4,2))
    noise=np.concatenate([np.tile(e,(1,5,1,1)),extra],1)
    check,_,_=simulate(d,e,80,TESTS[:2])
    diff=(check[:,1,:,0]-check[:,2,:,0]).mean(-1)
    gap=float(max(abs(check[:,0]-d["old"][:,1,:,:3]).max(),abs(diff-old).max()))
    assert gap<1.e-8
    y,choice,elapsed=simulate(d,noise,160,TESTS,True)
    return dict(y=y,which=choice,time_ms=elapsed),gap
