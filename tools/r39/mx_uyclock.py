"""Only for controllers with identical outputs through tick 39. The original 275 ms runs remain separate."""
from ut_worker import *
from uj_core import T
from mx_utclock import POP,read,tag,group
from mx_flow import DIR,TOP,Task
from mx_yadirect import bound
from pathlib import Path
import os
import mx_utclock as old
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
            if k==39:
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
                    np.testing.assert_array_equal(new[:15],z[:15])
                    np.testing.assert_array_equal(mat[:15],H[:15])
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

def plan():
    f=old.plan()["clock"].files+("mx_utclock.py","mx_uyclock.py",TOP/"experiments/r39/uy_timing.md",DIR/"uxclock/clock/done.json",
        *(DIR/"ujbase"/group(r,i)/"done.json"for r,i in POP))
    return {"clock":Task("mx_uyclock.py",files=f,cpu=4)}
if __name__=="__main__":
    assert not T[:15*6,18:].any()and T[15*6:16*6,18:].any()
    for r,i in POP:
        d=read(r,i)
        assert not d["joint_M"][:,:15,:,18:].any()
    bound(old.run,episode=episode)(Path(os.environ["MX_OUT"]))
