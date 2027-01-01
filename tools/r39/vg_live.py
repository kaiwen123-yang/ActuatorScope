"""Real wall-clock closed loop, immutable prefix snapshots and parallel finite trajectory tests."""
from types import SimpleNamespace as Box
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Late
from copy import deepcopy
from time import perf_counter as now,sleep
from vd_live import *
from mx_core import Geometry
from vd_plan import simulate,cost,proposal
from mx_yadirect import bound
from threading import local
thread=local()
TICKS=(1,24,32)
class Copy:
    def __init__(self,o):self.snap=deepcopy(o.state())
    def state(self):return deepcopy(self.snap)
def capture(a):
    p=a.ctrl.pi
    ctrl=Box(pi=Box(**{k:deepcopy(getattr(p,k))for k in ("committed","previous_error","step","ki","lateral","last","mass","preview","integral")}),
             offset=a.ctrl.offset.copy(),adjust=a.ctrl.adjust)
    old=Copy(a.obs.filter.obs.device.o)
    return Box(coef=a.coef.copy(),j=a.j,ref=deepcopy(a.ref),ctrl=ctrl,geom=Geometry(a.geom.q0),
         obs=Box(filter=Box(obs=Box(device=Box(o=old)))))
def fast(g,models,initial,past,pose=True,rounds=2):
    pool=thread.pool;z=initial.copy();first=None;diag=[];count=0;best=0.
    for it in range(rounds):
        jobs=[pool.submit(simulate,w,z,True,True)for w in models]
        r=[f.result()for f in jobs];count+=len(r)
        if first is None:first=np.stack([cost(q,past)[0]for q in r])
        step,margin,ok,ratio=proposal(g,models[0],z,r,first,past,pose,1. if not it else .47)
        dz=models[0]["basis"]@step
        chosen=0.;proposal_z=z
        if ok:
            factors=(1.,.55,.27,.12,.05,.02)
            jobs=[[pool.submit(simulate,w,z+f*dz)for w in models]for f in factors]
            tests=[np.stack([cost(x.result(),past)[0]for x in q])for q in jobs]
            count+=len(models)*len(factors)
            for f,y in zip(factors,tests):
                e=(y-first).max(0)
                if e[:2].max()>=-1.e-7 or e[2:].max()>1.e-7:continue
                value=-(.25*e[0]+.75*e[1])
                if value>best+1.e-8:
                    best=value;proposal_z=z+f*dz;chosen=f;break
        diag.append([ok,margin,chosen,ratio,best,abs(proposal_z-z).max()])
        if not chosen:break
        z=proposal_z
    assert not (z[:5]-initial[:5]).any()and abs(z).max()<=CAP+1.e-9
    return z,diag,count
def compute(pool,f,obs,k,nets,tail):
    thread.pool=pool
    z,stats,count=bound(update,search=fast)(f,obs,None,k,nets,"paired",tail,True,2)
    return z,now(),count
def trial(s,r,i,b,high,pool,timed=True,record=None):
    replay=record is not None;m,weights,nets=b
    a=controller(s,m,weights[0][0],geometry=False);env=init_world(s,r,i,2,0)
    tape=np.zeros((64,6));wire=[];obs=[];log=[];flags=[];signal=[];accepted={}
    elapsed=[];miss=[];jobs={};stamps={};waits={};captures={}
    start=now()
    try:
        for k in range(64):
            due=start+.05*k if timed else now()
            if timed and now()<due:sleep(max(0.,due-now()))
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k-5 in TICKS:
                j=k-5;use=False
                if replay:
                    if j in record["accepted"]:z=record["accepted"][j];use=True
                else:
                    try:
                        z,t,_=jobs[j].result(timeout=max(0.,due+.025-now())if timed else None)
                        use=not any(miss[j:])and(not timed or max(t,now())<=due+.025)
                    except Late:pass
                    waits[j]=now()-stamps[j]
                if use:
                    assert np.array_equal(z[:5],tape[j+1:k+1])
                    tape[j+1:]=z;accepted[j]=z.copy()
            p=a.ctrl.pi;state=p.integral,p.previous_error
            u,_,pred,hit=a.step(k,y);obs.append(sense(a,k,y,u))
            if k in TICKS and not replay:
                stamps[k]=due;ctx=capture(a)
                jobs[k]=high.submit(compute,pool,ctx,tuple(obs),k,nets,tape[k+1:].copy())
                captures[k]=now()-due
            if k<63 and tape[k+1].any():hit=amend(a,u,tape[k+1])or hit
            dt=now()-due;late=record["miss"][k]if replay else bool(timed and dt>.05)
            if late:p.committed=p.last.copy();p.integral,p.previous_error=state
            elapsed.append(dt);miss.append(late);flags.append(hit and not late)
            wire.append(u.copy());signal.append(pred);log.append(env.advance(k,u))
    finally:env.reset_parameters()
    y,_=report(a,log,signal,flags,wire);commands=np.stack(wire)
    if replay:return y,commands
    clocks=[]
    for k in TICKS:
        z,t,c=jobs[k].result()
        clocks.append(dict(r=r,i=i,tick=k,plan_ms=1000*(t-stamps[k]),dispatch_ms=1000*waits[k],
              capture_ms=captures[k]*1000.,ready=int(k in accepted),forecasts=c))
    return y,commands,clocks,dict(miss=miss,accepted=accepted,elapsed=elapsed)
def verify_case(s,r,i,b,high,pool,timed):
    y,u,t,record=trial(s,r,i,b,high,pool,timed)
    v,w=trial(s,r,i,b,high,pool,False,record)
    gap=float(max(abs(y-v).max(),abs(u-w).max()))
    assert gap<1.e-9
    return y,u,t,dict(r=r,i=i,ready=len(record["accepted"]),misses=int(sum(record["miss"])),peak_ms=max(record["elapsed"])*1000.,gap=gap),record
