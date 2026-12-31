"""Full-trajectory warm execution. The waiting length is announced before nonlinear screening.
The k=24 sensing job starts only after its own command is committed."""
import numpy as np
from zz_clock import (prepare,initialize,now,sleep,Miss,ThreadPoolExecutor,parallel_screen,controller,init_world,
    probe,request,state,packet,report,wrap,episode,plant,sw_sample,joint_contact)
from mx_zgwait import delayed,GF
from mx_core import Geometry
from zs_basis import indicators,PEAK,full,matrix
from zp_move import sim,worlds
from zk_solve import spline
from zm_live import compress
from zn_graph import attach
from zz_clock import TF
from math import ceil
TIME_FILES=GF+TF+("zg_live.py",)
def split(w,B,central):
    a=sim(w,basis=B,log=central)
    if not central:return a["y"],a["G"]
    v,W=compress(a,w)
    z=a["segments"].reshape(39,5,13,49)
    pk=z[np.arange(39)[:,None],z[:,:,:,0].argmax(1),np.arange(13)]
    return a["y"],a["G"],v,W,pk
def timed_plan(pt,mode,pool,engine,cut,notice):
    v,d,past,q0,qr,delta=pt
    t0=now();S=spline();W=worlds(v)
    jobs=[[pool.submit(split,w,np.ascontiguousarray(S[:,j:j+8]),k==0)
        for j in range(0,40,8)]for k,w in enumerate(W)]
    geo=Geometry(q0);q=(v,d,past,geo,qr,delta)
    raw=[f.result()for f in jobs[0]]
    b0=dict(v=v,y=raw[0][0],G=np.hstack([t[1]for t in raw]),trace=raw[0][2])
    g=np.ascontiguousarray(np.concatenate([z[3]for z in raw],axis=-1)[:,:,:234])
    peak=raw[0][4][:,:,0]
    J=np.concatenate([t[4][:,:,1:]for t in raw],axis=-1)[:,:,:234]
    lift,net,_=attach(v,d,b0,g,engine)
    b=[b0]
    for j in (1,2):
        z=[a.result()for a in jobs[j]]
        b.append(dict(v=W[j],y=z[0][0],G=np.hstack([h[1]for h in z])))
    x=indicators(q,b,g,lift,net)
    x["integrated"]=x["ref"].copy();x["integrated"][:,30:43]=peak
    x["W"]=(g.reshape(-1,234)@matrix()).reshape(39,49,60)
    x["W"][:,30:43]=J@matrix()
    A=np.stack([full(x["h"],past,u["y"],u["G"])[1]for u in b+[net]])
    assert abs(b0["y"][PEAK]-peak.max(0)).max()<1.e-7
    t1=now()
    B=engine.forecast(x);C=engine.solve(x);C["coeff"]=C["L"]@C["v"]
    t2=now()
    elapsed=(t2-cut)*1000.
    lag=5 if mode=="fixed"else int(np.clip(ceil((elapsed+60.-25.)/50.),1,5))
    notice.append(lag)
    u=delayed((q,b,g,lift,net,x),A,B,C,lag,evaluator=lambda *args:parallel_screen(pool,*args))
    assert not u[:lag].any()
    end=now()
    return u,np.diff([t0,t1,t2,end])*1000.,end,lag
def timed(s,r,i,resources,mode,worker,pool,pace=True):
    m,w,gate,engine,_=resources
    a=controller(s,m,w);env=init_world(s,r,i,2);ready=False;used=False
    obs=[];cmd=[];sig=[];masks=[];log=[];notice=[];late=[];tick=[];u0=np.zeros((39,6));tap=0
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
            if k==25 and not pace:job.result()
            if k>24 and notice and k==24+notice[0]:
                try:
                    v,step,end,L=job.result(timeout=max(0.,due+.025-now())if pace else None)
                    ready=(not pace or max(end,now())<=due+.025)
                except Miss:ready=False
                if ready and not any(late)and v.any():
                    p.preview[k:63]=anchor[L:]+v[L:];used=True;u0=v.copy()
            c,f,h,hit=a.step(k,y);cmd.append(c.copy())
            if k==18:tap=2*int(request(state(a,obs,cmd),gate)[0][-1])
            if k==24:
                cut=due
                pt=packet(a,state(a,obs,cmd),engine,True)
                job=worker.submit(timed_plan,pt,mode,pool,engine,cut,notice)
            stop=now();missed=bool(pace and stop>due+.05)
            if missed:
                p.committed=c.copy();p.integral,p.previous_error=old
                if used:p.preview[24:63]=anchor;used=False
            tick.append((stop-due)*1000.);late.append(missed);sig.append(h);masks.append(hit and not missed)
            log.append(env.advance(k,c))
    finally:env.reset_parameters()
    z,events,end,L=job.result()
    score,_=report(a,log,sig,masks,cmd)
    return dict(mode=mode,lag=L,active=int(used),ready=int(ready),tap=tap,misses=sum(late),
             plan_ms=1000.*(end-cut),budget_ms=50*L+25,max_tick=max(tick),cut_ms=tick[24],
             physical_ms=events[0],network_ms=events[1],solve_ms=events[2]),score,u0,np.stack(cmd),z
