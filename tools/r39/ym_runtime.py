"""Direct real-time software planner for the registered command differential. Does not read the experiment labels."""
from concurrent.futures import ThreadPoolExecutor,Future,TimeoutError as Late
from time import perf_counter as now,sleep
import numpy as np
from zz_clock import Integrated,gate_model,load_control,weigh,request,torch
from wo_runtime import run as previous_run
from wa_train import load as scenarios
from mx_ybfit import load as ports,design,pack
from mx_ydfit import load_event
from yj_model import load as online,observed
from ya_kin import info,partial
from zk_solve import spline,scale_for
from zk_forecast import noise,controls,sim,wave,flags
from dx_hnoise import draw_scenarios
from mx_yhseries import stress
from yc_solve import T,candidates,feasible,worlds,recheck,detached,project,backtrack
from yh_policy import direct
from yl_policy import fields as candidates_for
from mx_core import Geometry
from zk_io import state,controller,init_world,report
from yc_feedback import Shadow
from zv_fast import packet
from zn_graph import FastLift
class Estimator(Integrated):
    def __init__(self,with_new):
        super().__init__()
        self.models={"joint":ports("joint","cuda"),"event":load_event("event","cuda")}
        self.models.update({k:online(k,"cuda")for k in with_new})
    @torch.no_grad()
    def response(self,d,k):
        nets=self.models[k]
        s=nets[0][1]
        inp=design(d,s)if k in ("joint","event")else observed(d,s,k)
        def go(*a):
            outputs=[net(*a)for net,_ in nets]
            v,J,G,p=[torch.stack([t[j][0,0]for t in outputs])for j in range(4)]
            return v.mean(0),J.mean(0)[:,30:43],J.mean(0)[:,49:],G.mean(0),G,p.mean(0)
        v,j,h,g,w,p=self.call("direct_"+k,go,[b.astype("f")for b in inp])
        return dict(z=v,J=j,M=h,G=g,votes=w,prob=p)
def machines(cuts=()):
    torch.set_num_threads(1)
    engine=Estimator(cuts);partial()
    # wo_runtime uses the resident prior tables for WA. No offline actions are passed in.
    return (load_control(["fuse"]),weigh()[0][0],engine,engine,None,None,scenarios("joint"),None,None,gate_model(),None)
def meters(v,j):
    d=partial()(v,basis=np.ascontiguousarray(spline()[:,j:j+8]),log=True)
    return np.concatenate((d["jac"][::50,15:21],d["jac"][::50,3:9]),1)
def observations(v,pool):
    return [pool.submit(meters,v,j)for j in range(0,40,8)]
def shape(w):
    d=sim(w,log=True)
    return w,controls(d).copy(),d["y"],wave(d["h"],w["args"][4])
def contrast(w,u,x):return info(detached(w,project(w,u)),x,False)
def direct_check(w,u,b,past):
    return flags(sim(detached(w,u))["y"],b,past)
def project_grid(w,ref,Z):
    value=ref+Z;prev=w["plan"][0,:6]
    origin=w["args"][0][90:96];lb=origin-.12;ub=origin+.12
    value[:,0]=prev
    for j in range(1,39):
        value[:,j]=np.minimum(np.maximum(value[:,j],np.maximum(lb,prev-.025)),np.minimum(ub,prev+.025))
        prev=value[:,j]
    return value
def filter_set(states,past,coeff,pool):
    if not coeff.any():return coeff
    movement=(T@coeff).reshape(39,6)
    sizes=np.array(candidates(coeff))
    # Search in blocks; order and tie breaking are identical to the serial implementation.
    for j in range(0,len(sizes),5):
        lev=sizes[j:j+5];levels=np.column_stack((lev,lev*.65)).ravel()
        paths=levels[:,None,None]*movement
        jobs=[]
        for w,u,b in states:
            v=project_grid(w,u,paths)
            jobs.append([pool.submit(direct_check,w,p,b,past)for p in v])
        values=np.stack([[f.result()for f in group]for group in jobs])
        valid=feasible(values.max(0)).reshape(-1,2)
        if valid[:,0].any():
            idx=int(np.argmax(valid[:,0]))
            return coeff*(lev[idx]*(.65 if valid[idx,1]else 1.))
    return coeff*0.
def representation(ctx,x,nominal,engine):
    v,history,past,q0,qr,offset=ctx
    w,t,y,trace=nominal
    scale=scale_for(dict(y=y))
    approx=FastLift(history,dict(trace=trace),engine)
    x.update(ref=trace,scale=scale,corrected=approx.base,aux=history["diag"],
            q=qr+np.exp(-np.arange(1,40)[:,None]/8.)*offset[None])
    return x
def planning(ctx,engine,pool,mode,more=None,debug=False):
    start=now();v,h,past,q0,qr,offset=ctx
    history=np.column_stack((h["ports"].reshape(25,-1),h["past"]))
    x=dict(h=history,past=past)
    cases=worlds(v)
    nominal=[pool.submit(shape,w)for w in cases]
    base=pool.submit(info,v,x)
    small=[pool.submit(info,w,x,False)for w in cases[1:]]
    extras=[pool.submit(info,stress(v,k,s),x,False)for k in range(5)for s in (-1,1)]
    extras.extend(pool.submit(info,noise(v,d),x,False)for d in draw_scenarios(39,seed=66311,count=2)[1:])
    meter=observations(v,pool)
    geo=Geometry(q0);representation(ctx,x,nominal[0].result(),engine)
    X,K,g,Y=base.result();u=X[:,43:49];x.update(X=X,K=K.astype("f"),integrated=X[:,:49])
    inputs={k:t[None,None]for k,t in x.items()};inputs["W"]=inputs["K"]
    features=pack(inputs,inputs["X"],inputs["K"])
    t0=now()
    b=engine.response(features,"joint")
    anchor=b["z"][:,43:49].astype(float)
    alts=[pool.submit(contrast,v,u+s*(anchor-u),x)for s in (.5,1.,1.5)]
    p=engine.response(features,"event")
    t1=now()
    states=[job.result()[:3]for job in nominal]
    x["DG"]=np.stack([g,*[a.result()for a in small]])
    x["D"]=np.stack([a.result()for a in alts+extras])
    M=np.concatenate([a.result()for a in meter],-1)[:,:,:234].astype("f").astype(float)
    t2=now()
    if mode in ("three","none"):
        # Prefix-derived physical maps can be prepared while the next packet is still in flight.
        message=more.result() if mode=="three"else np.zeros((5,18))
        features["new"]=(message-X[:5,43:])[None,None]
        b=engine.response(features,mode)
    for name,val in (("joint",b),("event",p)):
        x.update({name+"_"+k:t for k,t in val.items()})
    if mode=="hybrid":direction,proof=candidates_for(x,geo,"peak_off")
    else:direction,proof=direct(x,geo,"coarse"if mode in ("three","none")else mode)
    t3=now()
    alpha=filter_set(states,past,direction,pool)
    z=(T@alpha).reshape(39,6);H=(x["K"][:,49:]if mode=="hybrid"else b["M"]).astype(float)@alpha
    assert not z[:5].any()and not H[:6].any()and np.isfinite(H).all()and abs(z).max()<=.00080001
    finish=now();gap=0.
    if debug:
        a=backtrack(states,past,direction)[0]
        gap=float(abs(a-alpha).max());assert gap<1.e-11
    metrics=dict(seed_ms=1000.*(t0-start),inference_ms=1000.*(t1-t0),stress_ms=1000.*(t2-t1),
            policy_ms=1000.*(t3-t2),screen_ms=1000.*(finish-t3),serial_gap=gap,solved=int(proof[1]))
    return (z,H,M),finish,metrics
def trial(s,r,i,banks,mode,worker,pool,timed=True,frozen=None,debug=False):
    m,w,engine=banks[:3];gate=banks[-2]
    actor=Shadow(s,m,w,0,np.zeros((39,6)),np.zeros((39,12)),np.zeros((39,12,234)))
    actor.live=controller(s,m,w)
    errors=[];dur=[];feedback=[];logs=[];flags0=[];cmd=[];obs=[];arrivals=[]
    env=init_world(s,r,i,2,0)
    capture=0.;armed=False;usable=False;data=Future();start=now()
    try:
        for k in range(64):
            due=start+.05*k if timed else now()
            if timed and now()<due:sleep(max(0.,due-now()))
            y=env.sensed(k);obs.append(y.copy())
            if k==29:
                if frozen is None:
                    try:
                        bundle,end,stats=job.result(timeout=max(0.,due+.025-now())if timed else None)
                        armed=bool(not any(errors)and (not timed or max(now(),end)<=due+.025))
                    except Late:armed=False
                else:
                    armed=frozen["ready"];bundle=frozen["bundle"]
                if armed:
                    actor.v,actor.H,actor.M=bundle
                    actor.size=abs(actor.v).max();usable=bool(actor.size)
            regulators=[q.ctrl.pi for q in (actor.live,actor.base)]if k else []
            prior=[(b.integral,b.previous_error)for b in regulators]
            u,_,signal,clip=actor.step(k,y)
            cmd.append(u.copy())
            if frozen is None:
                if k==18:actor.tap=2*int(request(state(actor.live,obs,cmd),gate)[0][-1])
                if k==24:
                    cut=due
                    ctx=packet(actor.live,state(actor.live,obs,cmd),engine,True)
                    capture=1000.*(now()-due)
                    job=worker.submit(planning,ctx,engine,pool,mode,data,debug)
                if 25<=k<=27:
                    arrivals.append(np.r_[u,y])
                    if k==27:data.set_result(np.vstack((np.array(arrivals),np.zeros((2,18)))))
            elif k==18:actor.tap=frozen["tap"]
            end=now();miss=bool(timed and end>due+.05)if frozen is None else frozen["miss"][k]
            if miss:
                if k==18:actor.tap=0
                if not k:
                    for obj in (actor.live,actor.base):obj.ctrl.pi.committed=obj.ctrl.pi.last.copy()
                for b,z in zip(regulators,prior):
                    b.committed=b.last.copy();b.integral,b.previous_error=z
            errors.append(miss);dur.append(1000.*(end-due));feedback.append(signal);flags0.append(clip and not miss)
            logs.append(env.advance(k,u))
    finally:
        if not data.done():data.set_exception(RuntimeError("missing observation"))
        env.reset_parameters()
    value,_=report(actor.live,logs,feedback,flags0,cmd)
    if frozen is not None:return value,np.stack(cmd)
    wanted,finished,stats=job.result()
    receipt=dict(bundle=(actor.v.copy(),actor.H.copy(),actor.M.copy()),ready=armed,miss=errors,tap=actor.tap)
    detail=dict(**stats,ready=int(armed),used=int(usable),misses=sum(errors),peak_ms=max(dur),probe=int(bool(actor.tap)),
       capture_ms=capture,plan_ms=1000.*(finished-cut),requested=int(wanted[0].any()),cut18=dur[18],cut24=dur[24],
       cut29=dur[29],u_mrad=actor.size*1000.)
    return receipt,detail,value,np.stack(cmd)
