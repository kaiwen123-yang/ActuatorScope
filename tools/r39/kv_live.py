"""50 ms software feedback; maintain one command of actuator delay.
The late readout can only select actions computed without that readout. All branches are independent.
"""
from kv_bank import *
from jx_episode import rms,NOISE
from concurrent.futures import TimeoutError as Expired
import time
LIVE_FILES=K_FILES+("kv_live.py",)
POOL=11

def episode(sample,models,weights,seed,i,repeat=0,sub=2,updated=True,pulse=False,
            method="stay",async_pair=None,replay=None,prepared=None,forced=None,blind=False):
    timed=async_pair is not None
    planned=method!="stay"and forced is None
    assert not timed or(planned and prepared is None and replay is None)
    clock=perf_counter;env=init_world(sample,seed,i,sub,repeat)
    start=clock();agent=controller(sample,models,weights,updated,pulse,planned and prepared is None)
    prep=(clock()-start)*1000.
    cmd=[];issued=[];trace=[];ms=[];clip=[];loss=[];est=[];sensor=[];waited=0.
    selection=-1;cls=-1;ok=False;applied=False;aborted=False;edit=None;plan=prepared
    start=clock()
    try:
        for k in range(64):
            due=start+.05*k if timed else clock()
            if timed:
                gap=due-clock()
                if gap>0.:time.sleep(gap)
            t=clock();y=env.sensed(k)
            if not k:agent.start_step(y,sample[0]["d"]["m0"],sample[3])
            if k<20:agent.past_xy.append(agent.geom.terms(y[:6])[4][:2].copy())
            a=agent.ctrl.pi;prior=a.integral,a.previous_error
            u,f,s,cap=agent.step(k,y);select_ms=0.;stall=0.
            if k==19 and planned and prepared is None:
                cut=due;packet=seal(agent);args=(packet,models[1]["fuse"],models[3])
                if timed:future=async_pair[0].submit(bank,*args,async_pair[1])
                else:plan=bank(*args)
            if k==24:
                cls=agent.infer(models[2])
                if planned:
                    if timed:
                        b=clock()
                        try:
                            plan=future.result(timeout=max(0.,due+.025-b))
                            ready=bool(clock()<=due+.025 and plan[-1]<=due+.025)
                        except Expired:ready=False
                        stall=clock()-b
                    else:ready=True if replay is None else bool(replay[1])
                    if ready and not any(loss):
                        tick=clock();h=0 if blind else cls
                        selection=select(plan,h,reading(agent),weights,method)
                        move=plan[0][h,selection]
                        select_ms=(clock()-tick)*1.e3;ok=True
                    else:move=None
                else:move=forced
                if move is not None and abs(move).max()>1.e-10:
                    backup=a.preview[25:63].copy();cap=apply_now(agent,u,move,y);edit=move
            end=clock()
            late=(end>due+.05)if timed else (bool(replay[0][k])if replay is not None else False)
            issued.append(a.committed.copy())
            if late:
                a.committed=u.copy();a.integral,a.previous_error=prior
                if edit is not None:a.preview[25:63]=backup;aborted=True;edit=None
            if edit is not None and k<63 and abs(edit[k-19]).max()>1.e-10:applied=True
            trace.append(env.advance(k,u))
            cmd.append(u);ms.append([1000.*(end-due),1000.*(t-due),1000.*stall,select_ms])
            loss.append(late);clip.append(cap and not late);est.append(f);sensor.append(s)
    finally:env.reset_parameters()
    if timed:plan=future.result()
    v=np.vstack(trace);cmd=np.stack(cmd);loss=np.asarray(loss)
    np.testing.assert_array_equal(cmd[1:],np.where(loss[:-1,None],cmd[:-1],np.stack(issued)[:-1]))
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-agent.ref["q"]).max()<.12000001
    q=evaluate_contact(agent.ref,(v,np.array(sensor),np.r_[False,clip[:-1]],np.zeros(64),cmd))
    state=np.array(agent.sensor.estimate)if updated else None
    result=np.r_[q,rms(np.array(est)-v[::50,50])]
    elapsed=1000.*(plan[-1]-cut)if timed else 0.
    return dict(y=result,mask=loss,ms=np.asarray(ms),cmd=cmd,proof=agent.evidence(),setup=prep,
        flags=np.array([cls,selection,ok,applied,aborted,elapsed]),
        bank=plan[0]if planned else np.zeros((3,4,44,6)))
