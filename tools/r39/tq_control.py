"""Two-stage nonanticipative braking. Later inference consumes the executed prefix, never an oracle hold reaction."""
import time
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize,linprog,OptimizeWarning
import warnings
from tn_solver import (constraints,limit_rows,positions,geometry,simulate,verify,optimize,EPS)
from tn_arm import (seed,material,context,system,noise,task_axis,estimator,identify,plant,model)
from tl_plant import pack,Causal
CUT=32
START=38
RADIUS=.00150
RULES=("classic","neural","direct")
ALL=("hold",*(f"{k}_{v}"for k in RULES for v in ("once","twice","late")))
def init():
    seed(90111)
    return {k:model(k) for k in ("coupled","direct")}
def assess(d,co,nets,rule):
    x=estimator(d,nets["coupled" if rule=="neural"else "direct"]) if rule!="classic"else None
    pars=[];fit=[]
    for m in (0,2):
        model0,checks=identify(d,co,m,x,4,0. if x is None else .38)
        pars.append(model0);fit.append([checks["score"],checks["steps"]])
    return pars,np.array(fit)
def passage(tr,profile,gain,r,i,sub,rep,wire,cut=CUT):
    sys=system(tr,profile,r,i,sub)
    kp=sys.args[0][30:36].copy()
    y=[];x=[];prior=[];geo=[]
    reader=Causal(tr.q0,"brake",task_axis(tr))
    noisy=noise(r,i,len(wire),rep,after=15)
    for k in range(cut+1):
        if k==2:sys.args[0][30:36]=kp*gain
        q=np.r_[sys.x[12:18],sys.x[24:30]]+noisy[k];y.append(q)
        a,b,c=reader.measure(k,q,wire[k],tr.target[k*50])
        x.append(a);prior.append(b);geo.append(c)
        if k<cut:sys.step(wire[k],tr.e[k*50:k*50+50])
    return dict(obs=np.stack(y),x=np.stack(x),pri=np.stack(prior),geometry=np.stack(geo),cut=cut)
def later(d,live,delta):
    assert np.array_equal(live["obs"][:len(d.obs)],d.obs)
    return SimpleNamespace(**dict(vars(d),**live,cmd=d.cmd+delta))
def recovery(u,raw,co,pars,radius=.00105):
    # u is the old accepted upper plan, raw is the no-edit lead trajectory known from already acquired samples.
    worlds=[geometry(u,p,co,START)for p in pars]
    B=worlds[0]["B"]
    limits=[];deficit=[];slopes=[];goals=[];rights=[];rates=[];debt=[]
    for p,w in zip(pars,worlds):
        y=positions(u,simulate(p,co,raw,u.goal))
        delta=w["y"]-y
        allowed=.40*np.maximum(0.,-delta)
        scale=np.linalg.norm(w["J"],axis=-1)
        valid=scale>1.e-7
        A,b,c,H=constraints(w,radius,True)
        n=int(valid.sum())
        b[:n]=allowed[valid]/(radius*scale[valid])
        b[:n]=np.minimum(b[:n],2.)
        owed=np.maximum(delta,0.)/(radius*scale).clip(1.e-10)
        price=np.minimum(2.,owed)
        c[:n]*=1.+price[valid]
        goals.append(.50*H[0]+.32*H[2]+.4*H[3]+.16*(price@H))
        slopes.append(A);rights.append(b);rates.append(c)
        # The actual terminal task and RMS are assessed on both policies after the loop.
        limits.append(allowed);debt.append(owed)
        deficit.append(delta)
    L,v=limit_rows(u.cmd,u.q,B,radius)
    T=np.kron(B,np.eye(6))
    base=(u.cmd-raw).ravel()
    e=np.vstack([T,-T]);bound=np.r_[RADIUS-base,RADIUS+base]/radius
    keep=(abs(e).sum(1)>1.e-9)&(bound<1.00001)
    A=np.vstack((*slopes,L,e[keep]))
    maxstep=np.r_[np.concatenate(rights),v,np.maximum(0.,bound[keep])]
    margin=np.r_[np.concatenate(rates),np.zeros(len(v)+int(keep.sum()))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        sol=linprog(np.r_[np.zeros(48),-1.],np.column_stack((A,margin)),maxstep,
                    bounds=[(-1.,1.)]*48+[(0.,2.)],method="highs",
                    options={"threads":1,"primal_feasibility_tolerance":1.e-8,"dual_feasibility_tolerance":1.e-8})
    move=np.zeros_like(raw)
    count=0;scale0=0.;maxgain=0.;level=0.;status=0
    if sol.success and sol.x[-1]>1.e-7:
        level=float(sol.x[-1]);rhs=maxstep-.50*level*margin
        D=np.diff(np.eye(48).reshape(8,6,48),axis=0).reshape(-1,48)
        H=np.eye(48)+.55*D.T@D
        q=np.mean(goals,0)
        trial=minimize(lambda z:(.5*z@H@z+q@z,H@z+q),sol.x[:-1],jac=True,method="SLSQP",
                 bounds=[(-1.,1.)]*48,constraints=dict(type="ineq",fun=lambda z:rhs-A@z,jac=lambda z:-A),
                 options=dict(maxiter=75,ftol=1.e-9))
        ok=trial.success and np.max(A@trial.x-rhs)<1.e-7
        z=trial.x if ok else sol.x[:-1];status=1 if ok else 2
        direction=radius*(B@z.reshape(8,6))
        for a in (1.,.60,.30,.15,.075,.035,.015):
            candidate=u.cmd+a*direction
            gain=[]
            for w,h in zip(worlds,limits):
                cost,clipped=verify(u,co,w,candidate);count+=1
                if clipped>1.e-9 or cost[0]>=-EPS or (cost[1:]-h[1:]>EPS).any():break
                gain.append(-cost[0])
            if len(gain)==len(worlds):
                maxgain=min(gain);scale0=a;move=a*direction;break
    return move,np.array([status,level,scale0,count,maxgain,abs(move).max(),int((np.asarray(deficit)>EPS).any())])
def condition(r,i,h,den,rep,nets,case="dev",subset=RULES):
    tr,profile,gain=material(r,i,"brake",h,case)
    d,co=context(r,i,h,den,rep=rep,case=case)
    base=d.cmd;zero=base*0.
    warm=passage(tr,profile,gain,r,i,den,rep,base)
    blank=later(d,warm,zero)
    plans=[zero];proof=[];fore=[];timing=[];history=[]
    for rule in subset:
        t0=time.perf_counter()
        pars,info=assess(d,co,nets,rule)
        view=[geometry(d,p,co,24)for p in pars]
        change,cert=optimize(d,co,view)
        t1=time.perf_counter()
        feedback=passage(tr,profile,gain,r,i,den,rep,base+change)
        assert np.array_equal(feedback["obs"][:25],warm["obs"][:25])
        act=later(d,feedback,change)
        t2=time.perf_counter()
        new,stats=assess(act,co,nets,rule)
        repair,check=recovery(act,base,co,new)
        t3=time.perf_counter()
        null,other=assess(blank,co,nets,rule)
        late,tail=recovery(blank,base,co,null)
        t4=time.perf_counter()
        plans.extend([change,change+repair,late]);proof.append([cert,check,tail])
        history.append(feedback["obs"]);fore.append([info,stats,other])
        timing.append([t1-t0,t3-t2,t4-t3])
        assert not change[:24].any()and not repair[:START].any()and not late[:START].any()
    z=np.stack(plans)
    assert abs(z).max()<=RADIUS+1.e-9
    assert abs(np.diff(z+base,axis=1)).max()<=.02500001 and abs(z+base-d.q).max()<=.12000001
    return dict(cmd=base,delta=z,proof=np.stack(proof),fit=np.array(fore),time=np.array(timing),
                prefix=d.obs,feedback=np.stack(history),blank=warm["obs"])
