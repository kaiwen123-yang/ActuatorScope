"""Isolated high-level process. One secondary observer consumes only the debiased stream already received."""
from types import SimpleNamespace as Box
from concurrent.futures import ProcessPoolExecutor,TimeoutError as Late
from multiprocessing import get_context
from time import perf_counter as now,sleep
from vk_worker import capture,worlds,precompute,Geometry
from mx_yadirect import bound
from zk_io import controller,load_control,weigh,init_world,report
from mx_vbfit import models,setup
from uj_core import model,anchor,update,rows,cmdmaps,Shadow,sense
import numpy as np
def init():
    global m,w,n
    setup(74002);m=load_control(["fuse"]);w=weigh()[0][0];n=models("paired")
def start(q0,tape,z,j,sign,mass,qr):
    global remote,g,boot
    g=Geometry(q0)
    precompute(qr,33)
    s=({"d":{"q":q0},"tape":tape,"geo":g},z,j,sign)
    remote=controller(s,m,w,geometry=False);boot=mass,sign
def packet(k,y,u):
    if k==0:remote.start_step(y,*boot)
    remote.ctrl.pi.committed=u.copy()
    wire=remote.step(k,y)[0]
    assert np.array_equal(wire,u)
def plan(live,base,obs,clean,alpha):
    live.geom=g;base.geom=g
    assert remote.ctrl.pi.step==33
    np.testing.assert_array_equal(remote.ctrl.pi.committed,base.ctrl.pi.committed)
    local=bound(model,world_set=worlds)
    matched=bound(anchor,model=local,observer=lambda *args:remote)
    cases=matched(Box(live=live,base=base),None,None,None,n,clean,None,None,obs)
    values=rows(cases,g,alpha)
    move,stats=update(cases,alpha,values,True)
    return move,stats,now()
def make():
    return ProcessPoolExecutor(1,mp_context=get_context("spawn"),initializer=init)
def episode(s,r,i,info,m,w,worker,timed=True,record=None):
    alpha=info["alpha"][0,0];M=info["joint_M"][0].astype(float);R=info["raw"][0].astype(float)
    z,H=cmdmaps(alpha,M);actor=Shadow(s,m,w,0,z,H,R)
    env=init_world(s,r,i,2,0);wire=[];trace=[];flags=[];sig=[];ob=[];clean=[];miss=[];duration=[];jobs=[]
    begin=now();taken=False;move=alpha;normal=record is None
    try:
        for k in range(64):
            due=begin+k*.05 if timed else now()
            if timed and now()<due:sleep(max(0.,due-now()))
            y=env.sensed(k)
            if k==37:
                if normal:
                    try:
                        candidate,meta,finished=future.result(timeout=max(0.,due+.025-now())if timed else None)
                        taken=not any(miss)and(not timed or max(finished,now())<=due+.025)
                    except Late:taken=False
                    stamp=now()
                else:taken=record["taken"];candidate=record["chosen"]
                if taken:
                    move=candidate
                    new,mat=cmdmaps(move,M)
                    assert abs(new[:13]-z[:13]).max()<1.e-10 and abs(mat[:14]-H[:14]).max()<1.e-7
                    actor.v,actor.H=new,mat
            old=[q.ctrl.pi for q in (actor.live,actor.base)]if k else []
            last=[(q.integral,q.previous_error)for q in old]
            j=k-25;obs=y
            if 31<=k<=32:obs=y-(H[j]+R[j,:,:6*j]@actor.residual[:6*j])
            u,b,f,hit=actor.step(k,y)
            if k<=32 and normal:
                if k==0:
                    jobs.append(worker.submit(start,actor.base.ref["q"].copy(),s[0]["tape"],actor.base.coef.copy(),actor.base.j,s[3],s[0]["d"]["m0"],actor.base.ref["qr"]))
                jobs.append(worker.submit(packet,k,obs.copy(),b.copy()))
                ob.append(sense(actor.live,k,y,u));clean.append(sense(actor.base,k,obs,b))
                if k==32:
                    origin=due
                    future=worker.submit(plan,capture(actor.live),capture(actor.base),ob,clean,alpha)
            end=now();late=bool(timed and end>due+.05)if normal else record["miss"][k]
            if late:
                if not k:
                    for q in (actor.live,actor.base):q.ctrl.pi.committed=q.ctrl.pi.last.copy()
                for q,r0 in zip(old,last):q.committed=q.last.copy();q.integral,q.previous_error=r0
            miss.append(late);duration.append(1000.*(end-due));wire.append(u);trace.append(env.advance(k,u));flags.append(hit and not late);sig.append(f)
    finally:env.reset_parameters()
    y,_=report(actor.live,trace,sig,flags,wire)
    if not normal:return y,np.stack(wire)
    for job in jobs:job.result()
    target,meta,finished=future.result()
    note=dict(root=r,parent=i,plan_ms=1000.*(finished-origin),delivery_ms=1000.*(stamp-origin),ready=int(taken),
             changed=int(abs(move-alpha).max()>1.e-10),miss=sum(miss),peak_ms=max(duration),wanted=int(abs(target-alpha).max()>1.e-10))
    return y,np.stack(wire),note,dict(taken=taken,chosen=move,miss=miss,target=target)
