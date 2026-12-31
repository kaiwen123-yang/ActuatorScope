"""CPU pipeline for the new gradient controller. Time includes k=24 state extraction.
Commitment is delayed by L new packets with an immutable earlier command prefix.
"""
from pathlib import Path
from time import perf_counter as clock,sleep
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Expired
from functools import lru_cache
import numpy as np
from mx_core import Geometry,clip_command
from zk_io import state,report,controller,init_world,sw_sample,load_control,weigh,plant
from zk_solve import (spline,sim,wave,make,surface,belief,support,draw_scenarios,noise,
                       PEAK,DRY,RATIOS,flags,ensemble,direction)
from zl_path import learned,models,score
from zm_ensemble import PFILES
from lh_freedom import all_steps
from zk_forecast import kernel
from dx_contactctl import joint_contact
LIVE=PFILES+("zm_live.py",)
def compress(a,w):
    v=a["h"];goal=w["args"][4]
    y=wave(v,goal)
    raw=np.column_stack((v[:,0]-goal[:,3],(v[:,3:5]-goal[:,:2])*1000.,v[:,12:24])).reshape(39,50,15)
    top=np.column_stack([v[:,0],abs(v[:,12:24])]).reshape(39,50,13).argmax(1)
    j=a["jac"].reshape(39,50,21,48);base=j.mean(1)
    second=np.einsum("ntj,ntjk->njk",raw,j[:,:,:15])/(50.*np.maximum(1.e-12,y[:,15:30,None]))
    ids=np.r_[0,3:15];peak=j[np.arange(39)[:,None],top,ids]
    sign=np.sign(raw[np.arange(39)[:,None],top,ids]);sign[:,0]=1.
    return y,np.concatenate((base[:,:15],second,sign[:,:,None]*peak,base[:,15:]),1)
def part(w,S,full):
    a=sim(w,basis=S,log=full)
    y,J=compress(a,w)if full else (None,None)
    return a["y"],a["G"],y,J
def assemble(v,et):
    values=[j.result()for j in et];base=values[0]
    b=dict(v=v,G=np.hstack([a[1]for a in values]),y=base[0],trace=base[2])
    W=np.ascontiguousarray(np.concatenate([a[3]for a in values],axis=-1)[:,:,:234])if base[3]is not None else None
    return b,W
def observe(a,obs,cmd,nets):
    d=state(a,obs,cmd);p,s=belief(d,nets)
    co=a.context_table()[5:].copy()
    v=make(a,d,p[:6],surface(a,d),p,co)
    ctx=dict(ports=d["per"],past=np.concatenate((d["obs"],d["memory"]),-1),
             diag=np.r_[d["diag"],p[:11],s[:11]])
    return v,ctx,support(a,d),a.geom.q0.copy(),a.ref["qr"][25:].copy()
def plan(packet,reader,lag,pool,mode):
    start=clock()
    v,ctx,past,q0,qr=packet;B=spline()
    worlds=[v]
    if mode!="guard":
        worlds.extend(noise(v,q)for q in draw_scenarios(39,seed=490801,count=1)[1:])
    tasks=[[pool.submit(part,w,np.ascontiguousarray(B[:,k:k+8]),j==0)
        for k in range(0,40,8)]for j,w in enumerate(worlds)]
    geo=Geometry(q0)
    b,W=assemble(v,tasks[0]);t1=clock()
    lift,net,_=learned(v,ctx,b,W,reader)
    modes=[b]+[assemble(w,t)[0]for w,t in zip(worlds[1:],tasks[1:])]
    schedule=np.ones(39);schedule[:lag]=0.
    u=direction([*modes,net],past,geo,qr,width=8. if mode=="wide"else 5.,axis=.45,window=schedule)
    assert not u[:lag].any()
    t2=clock()
    def online(k,z):
        q=sim(worlds[k],z,log=k==0)
        return q["y"],wave(q["h"],v["args"][4])if k==0 else None
    scales=np.array(RATIOS);moves=scales[:,None,None]*u
    queue=[[pool.submit(online,k,z)for z in moves]for k in range(len(worlds))]
    pred=[job.result()for job in queue[0]]
    data=(moves,np.stack([q[0]for q in pred]),np.stack([q[1]for q in pred]))
    f0,f1=score(lift,b,past,data)
    d=np.maximum(f0,f1)
    for i,arr in enumerate(queue[1:],1):
        d=np.maximum(d,flags(np.stack([job.result()[0]for job in arr]),modes[i]["y"],past))
    ok=(d[:,:2].max(-1)<-DRY)&(d[:,2:].max(-1)<=DRY)
    chosen=np.where(ok,-d[:,1],0.).argmax()
    edit=moves[chosen]if ok[chosen]else u*0.
    end=clock()
    return edit,np.diff([start,t1,t2,end])*1000,end
def run(s,m,w,nets,reader,r,i,lag,mode,worker,pool,timed=True):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    wire=[];obs=[];v=[];sig=[];mask=[];ready=False;active=False;misses=[];dt=[];spent=0.
    assert 1<=lag<=12
    start=clock()
    try:
        for k in range(64):
            due=start+k*.05 if timed else clock()
            if due>clock():sleep(max(0.,due-clock()))
            y=env.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            p=a.ctrl.pi;old=p.integral,p.previous_error;pulse=0.
            if k==24+lag:
                t0=clock()
                try:
                    z,T,end=job.result(timeout=max(0.,due+.025-t0)if timed else None)
                    ready=not timed or max(end,clock())<=due+.025
                except Expired:ready=False
                spent=(clock()-t0)*1000.
                if ready and not any(misses)and abs(z).max()>1.e-10:
                    p.preview[k:63]+=z[lag:];active=True
            u,f,h,hit=a.step(k,y);wire.append(u)
            if k==24:
                cut=due
                packet=observe(a,obs,wire,nets)
                job=worker.submit(plan,packet,reader,lag,pool,mode)
            at=clock();late=timed and at>due+.05
            if late:
                p.committed=u.copy();p.integral,p.previous_error=old
                if active:
                    p.preview[24+lag:63]-=z[lag:]
                    active=False
            dt.append((at-due)*1000.);misses.append(late)
            mask.append(hit and not late);sig.append(h);v.append(env.advance(k,u))
    finally:env.reset_parameters()
    z,T,end=job.result()
    out,_=report(a,v,sig,mask,wire)
    return dict(ready=int(ready),active=int(active),misses=sum(misses),cut_ms=dt[24],spent_ms=spent,
         max_ms=max(dt),plan_ms=1000*(end-cut),deriv_ms=T[0],lift_ms=T[1],screen_ms=T[2],
         move_mrad=float(abs(z).max())*1.e3),out,z,np.stack(wire)
def models_live():
    m=load_control(["fuse"]);ws=weigh();n=ensemble("joint");readers=models("tangent")
    kernel();all_steps()
    return m,ws,n,readers
