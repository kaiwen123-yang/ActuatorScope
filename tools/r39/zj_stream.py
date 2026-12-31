"""Pipelined pre-observation candidates and an independently screened backup. Software clock only."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Miss
from time import perf_counter as now,sleep
from zj_workers import Pool,WF,initialize
from zz_clock import (state,controller,init_world,probe,request,packet,compute,lift60,proposal,
                      report,episode,wrap,sim,joint_contact,RATIOS,DRY,score,flags)
from zi_preview import post_forecast,identify
from zf_retract import verify_trials,feasible
TIMING=WF+("zj_stream.py",)
def waves(items,goal):
    # The exact frame-start definitions used by the fixed original response head.
    v=np.stack(items)
    r=np.concatenate(((v[:,:,0]-goal[None,:,3])[:,:,None],(v[:,:,3:5]-goal[None,:,:2])*1000.,v[:,:,12:24]),-1)
    a=r.reshape(len(items),39,5,10,15)
    mean=a.mean(3).mean(2);rms=np.sqrt((a*a).mean(3).mean(2))
    peak=np.concatenate([v[:,:,0:1],abs(v[:,:,12:24])],2).reshape(len(items),39,50,13).max(2)
    u=v[:,:,6:12].reshape(len(items),39,5,10,6).mean(3).mean(2)
    return np.concatenate((mean,rms,peak,u),2)
def screen(pool,b,lift,past,ray,queue=None):
    if not ray.any():return ray*0.,0.
    moves=np.asarray(RATIOS)[:,None,None]*ray
    if queue is None:queue=[[pool.submit(sim,w["v"],u,log=j==0)for u in moves]for j,w in enumerate(b)]
    first=[f.result()for f in queue[0]]
    raw=np.stack([v["y"]for v in first])
    series=waves([v["h"]for v in first],b[0]["v"]["args"][4])
    a,c=score(lift,b[0],past,(moves,raw,series))
    q=np.maximum(a,c)
    for j in (1,2):
        y=np.stack([f.result()["y"]for f in queue[j]])
        q=np.maximum(q,flags(y,b[j]["y"],past))
    ok=feasible(q)
    value=np.where(ok,-q[:,1],0.);k=value.argmax()
    if not ok.any():return ray*0.,0.
    return moves[k],float(value[k])
def early(pt,model,which,work,pool):
    t=now()
    from zp_move import worlds,wave
    from zn_graph import FastLift
    v,ctx,past,*_=pt
    W=worlds(v)
    origins=[pool.submit(sim,w,log=j==0)for j,w in enumerate(W)]
    _,u,stamp,events,gap=work.get(which)
    start=now()
    moves=np.asarray(RATIOS)[:,None,None]*u
    queue=[[pool.submit(sim,w,a,log=j==0)for a in moves]for j,w in enumerate(W)]if u.any()else []
    base=[x.result()for x in origins]
    b=[dict(v=w,y=a["y"])for w,a in zip(W,base)]
    b[0]["trace"]=wave(base[0]["h"],v["args"][4])
    lift=FastLift(ctx,b[0],model)
    z,g=screen(pool,b,lift,past,u,queue)
    return z,g,stamp,events,gap,now(),start-t
def late(pt,model,pool):
    t=now()
    ctx=compute(pt,model,pool,lift60);x=ctx[-1]
    B=model.forecast(x);C=model.solve(x)
    u=proposal(ctx,B,C,"strict")
    z,score0=screen(pool,ctx[1],ctx[3],ctx[0][2],u)
    if z.any():
        reduced=.65*z
        if feasible(verify_trials(ctx,reduced[None])[0].max(0)):z=reduced
    return z,now(),t
def run(s,r,i,bundle,mode,work,worker,pool,pace=True):
    m,w,gate,model,_=bundle;work.setup(s)
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];cmd=[];v=[];sig=[];masks=[];dt=[];loss=[];tap=0;selected=0
    chosen=-1;used=early_ok=late_ok=False;z=np.zeros((39,6))
    start=now()
    try:
        for k in range(64):
            due=start+.05*k if pace else now()
            if now()<due:sleep(max(0.,due-now()))
            y=env.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            p=a.ctrl.pi;old=p.integral,p.previous_error
            if k==24:anchor=p.preview[24:63].copy()
            if k==25:
                try:
                    e,ret,_,_,_,end,_=pre.result(timeout=max(0.,due+.025-now())if pace else None)
                    early_ok=bool(not pace or max(end,now())<=due+.025)
                except Miss:early_ok=False
                if early_ok and not any(loss)and ret>(0. if mode=="pre1"else .01):
                    assert not e[0].any()
                    p.preview[25:63]=anchor[1:]+e[1:];z=e.copy();used=True;chosen=1
            if k==29 and mode!="pre1"and not used:
                try:
                    reference,stop,_=backup.result(timeout=max(0.,due+.025-now())if pace else None)
                    late_ok=bool(not pace or max(stop,now())<=due+.025)
                except Miss:late_ok=False
                if late_ok and not any(loss):
                    chosen=5
                    if reference.any():
                        assert not reference[:5].any()
                        p.preview[29:63]=anchor[5:]+reference[5:];z=reference.copy();used=True
            u,f,h,hit=a.step(k,y);cmd.append(u.copy())
            if k==18:tap=2*int(request(state(a,obs,cmd),gate)[0][-1])
            if k<=19:work.send(y,u,tap)
            if k==19:cut=due
            if k==24:
                measured=due
                d=state(a,obs,cmd);mu,sd=model.measure(d)
                class Estimated:
                    def measure(self,q):return mu,sd
                pt=packet(a,d,Estimated(),True);selected=identify(mu)
                pre=worker.submit(early,pt,model,selected,work,pool)
                if mode!="pre1":backup=worker.submit(late,pt,model,pool)
            at=now();miss=bool(pace and at>due+.05)
            if miss:
                p.committed=u.copy();p.integral,p.previous_error=old
                if used:p.preview[24:63]=anchor;used=False
            dt.append((at-due)*1000.);loss.append(miss);sig.append(h);masks.append(hit and not miss)
            v.append(env.advance(k,u))
    finally:env.reset_parameters()
    e,ret,stamp,events,gap,end,wait=pre.result()
    stamps=[stamp];gaps=[gap]
    for h in range(3):
        if h!=selected:
            _,_,q,_,t=work.get(h);stamps.append(q);gaps.append(t)
    if mode!="pre1":ref,end2,start2=backup.result()
    else:ref=None;end2=start2=measured
    if not any(loss):assert max(gaps)<1.e-9,gaps
    out,_=report(a,v,sig,masks,cmd)
    return dict(mode=mode,tap=tap,choice=selected,early_ready=int(early_ok),early_gain=ret,
          late_required=int(mode!="pre1"and chosen!=1),late_ready=int(late_ok),
          active=int(used),selected=chosen,misses=sum(loss),candidate_ms=1000.*(stamp-cut),all_ms=1000.*(max(stamps)-cut),
          tail_ms=1000.*(end-measured),post_wait_ms=1000.*wait,backup_total_ms=1000.*(end2-measured),
          backup_ms=1000.*(end2-start2),tick_ms=max(dt),cut_ms=dt[24],prefix_gap=max(gaps)),out,z,np.stack(cmd),e,ref
