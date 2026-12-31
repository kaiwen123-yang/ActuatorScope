"""Real software-clock execution of the two causal controllers. No hardware I/O."""
from pathlib import Path
from time import perf_counter as now,sleep
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Miss
import numpy as np
from mx_zxtrial import (XF,DIR,gate_model,load_B,load_C,load_control,weigh,models,ensemble,controller,
            sw_sample,state)
from mx_zygrade import GG,load as temporal_models
from zy_live import policy_stream,update,commit,CLOCKS,observed
from zv_engine import Resident,lift60,torch
from zv_fast import compute,packet,build,design
from zw_data import design as decision_inputs
from zx_joint import request,cdata,proposal,checked
from zk_io import init_world,probe,report,plant
from zk_solve import wrap,episode,RATIOS,DRY,flags,sim,wave,kernel
from zl_path import score
from dx_contactctl import joint_contact
from lh_freedom import all_steps
TF=XF+GG+("zz_clock.py","zy_live.py","mx_zxtrial.py",DIR/"zygrade/summary/done.json")
class Integrated(Resident):
    def __init__(self):
        super().__init__(ensemble("joint"),models("tangent"),load_B("coupled"))
        self.intent=[(m.cuda().eval(),s)for m,s in load_C("joint")]
    @torch.no_grad()
    def forecast(self,x):
        inp=design(build(x),self.local[0][1])
        def forward(*args):
            r=[m(*args)for m,s in self.local]
            G=torch.stack([z[2]for z in r])
            return G.mean(0)[0,0],torch.stack([z[3]for z in r]).mean(0)[0,0],torch.stack([z[4]for z in r]).mean(0)[0,0],G.std(0,unbiased=False)[0,0]
        G,sd,P,spread=self.call("map",forward,[z.astype("f")for z in inp])
        return dict(G=G.astype(float),sd=sd.astype(float),prob=P.astype(float),spread=spread.astype(float),
                    units=self.local[0][1]["g0"])
    @torch.no_grad()
    def solve(self,x):
        f=cdata(x)
        inp=decision_inputs(f,self.intent[0][1])
        def solve(*args):
            r=[m(*args)[0]for m,s in self.intent]
            return (torch.stack(r).mean(0)[0,0],)
        v=self.call("goal",solve,[z.astype("f")for z in inp])[0].astype(float)
        v=v/max(.03,np.linalg.norm(v))
        return dict(v=v,L=f["L"][0,0])
def initialize():
    kernel();all_steps()
    return load_control(["fuse"]),weigh()[0][0],gate_model(),Integrated(),temporal_models("closed")
def parallel_screen(pool,b,lift,past,u,ratios=RATIOS):
    def run(j,mv):
        z=sim(b[j]["v"],mv,log=j==0)
        return z["y"],wave(z["h"],b[j]["v"]["args"][4])if j==0 else None
    z=np.array(ratios)[:,None,None]*u
    tasks=[[pool.submit(run,i,t)for t in z]for i in range(3)]
    main=[f.result()for f in tasks[0]]
    v=(z,np.stack([t[0]for t in main]),np.stack([t[1]for t in main]))
    a,c=score(lift,b[0],past,v)
    q=np.maximum(a,c)
    for j in (1,2):
        q=np.maximum(q,flags(np.stack([f.result()[0]for f in tasks[j]]),b[j]["y"],past))
    ok=(q[:,:2].max(1)<-DRY)&(q[:,2:].max(1)<=DRY)
    win=int(np.where(ok,-q[:,1],0.).argmax())
    return (z[win]if ok.any()else np.zeros_like(u),)
def prepare(pt,engine,feedback,mode,pool):
    start=now();ctx=compute(pt,engine,pool,lift60);t=now();x=ctx[-1]
    if mode=="ABC":
        b=engine.forecast(x);c=engine.solve(x);u=proposal(ctx,b,c,"strict")
        stage=now();a=checked(ctx,u,b,evaluator=lambda *q:parallel_screen(pool,*q));end=now()
    else:
        assert mode=="rolling"
        a=policy_stream(x,feedback,"follow");stage=end=now()
    return a,np.diff([start,t,stage,end])*1000.,end
def realtime(s,r,i,bundle,mode,worker,pool,timed=True):
    m,w,gate,engine,feedback=bundle
    a=controller(s,m,w);world=init_world(s,r,i,2)
    obs=[];wire=[];log=[];hit=[];sig=[];late=[];history=[];delays=[]
    tap=0;ready=False;used=False;initial=None;index=0;z=np.zeros((39,6))
    start=now()
    try:
        for k in range(64):
            due=start+k*.05 if timed else now()
            if now()<due:sleep(max(0.,due-now()))
            y=world.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            p=a.ctrl.pi;old=p.integral,p.previous_error
            if k==24:anchor=p.preview[24:63].copy()
            if k==(29 if mode=="ABC"else 28):
                try:
                    value,detail,stop=job.result(timeout=max(0.,due+.025-now())if timed else None)
                    ready=bool(not timed or max(stop,now())<=due+.025)
                except Miss:ready=False
                if ready and not any(late):
                    if mode=="ABC":
                        z=value.copy()
                        if z.any():
                            assert not z[:5].any()
                            p.preview[29:63]=anchor[5:]+z[5:];used=True
                    else:stream,shadow=value;used=True
            u,f,h,mask=a.step(k,y);wire.append(u.copy())
            if k==18:
                trigger,values=request(state(a,obs,wire),gate);tap=2*int(trigger[-1])
            if k==24:
                cut=due
                pt=packet(a,state(a,obs,wire),engine,True)
                job=worker.submit(prepare,pt,engine,feedback,mode,pool)
            if mode=="rolling"and 24<=k<=CLOCKS[-1]:
                history.append(observed(a,k,u,y))
                if used:
                    for pos in range(24 if k==28 else k,k+1):
                        initial,delta=update(stream,shadow,initial,"follow",1.,pos,history[pos-24])
                        if delta is not None:
                            commit(a,k,index,delta,anchor,z);index+=1
            at=now();missed=bool(timed and at>due+.05)
            if missed:
                p.committed=u.copy();p.integral,p.previous_error=old
                if used:p.preview[24:63]=anchor;used=False
            late.append(missed);delays.append(1000.*(at-due))
            sig.append(h);hit.append(mask and not missed);log.append(world.advance(k,u))
    finally:world.reset_parameters()
    _,detail,stop=job.result()
    if mode=="rolling"and used:assert index==8
    out,_=report(a,log,sig,hit,wire)
    assert not z[:5].any()and abs(z).max()<=.005001
    return dict(mode=mode,tap=tap,ready=int(ready),active=int(used),misses=sum(late),knots=index,
       plan_ms=(stop-cut)*1000.,budget_ms=(275 if mode=="ABC"else 225),max_ms=max(delays),gate_ms=delays[18],
       cut_ms=delays[24],derive_ms=detail[0],map_ms=detail[1],screen_ms=detail[2]),out,z,np.stack(wire)
