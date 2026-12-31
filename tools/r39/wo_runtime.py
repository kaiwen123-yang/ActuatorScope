"""Single-stream execution with independent observer memory, time-ordered writes and explicit late fallback.
No measurement or precomputed action from the offline comparison is available to dispatch."""
from mx_wocorrect import (reader,NAMES,Stream,controller,init_world,probe,report,wrap,load_control,sw_sample,weigh,
        DIR,Task,result,verify,dep,Path,os,sys,json,export,np,PEOPLE,tag,inputs,F)
from mx_wocenter import components
from mx_wykernel import block,wire,spline
from mx_wdtrial import predict,inputs as features
from mx_wyfit import predict as estimate
from zv_fast import compute,build,packet
from zk_io import state
from zz_clock import parallel_screen
from zx_joint import Bforecast,Cforecast,cdata,request,map_to_tape
from wj_inverse import policy
from wa_solver import retained,action
from zj_risk import smaller
from mx_wtroutes import replay,meter,sim,controls,matrix
from jx_state import torch
from time import perf_counter as now,sleep
from concurrent.futures import ThreadPoolExecutor,TimeoutError as NotReady
from dx_contactctl import joint_contact
S=F+("wo_runtime.py","mx_wocorrect.py","mx_wocenter.py","zz_clock.py","zv_fast.py","wj_inverse.py")
MODES=("previous","primary","center_projected")
def initialize(accelerate=False):
    torch.set_num_threads(1)
    m,ws,n,read,B,C,field,H,R,learned,gate=components()
    wire()
    if accelerate:
        from zz_clock import Integrated
        n=read=Integrated()
    return m,ws[0][0],n,read,B,C,field,H,learned,gate,Stream("joint")
def estimate_ray(x,K,H):
    return estimate(build(x),K[None,None],H)["W"][0,0,:,43:].reshape(234,60).astype(float)
def predwire(K):
    return np.concatenate([task.result()[1]for task in K],-1)[:,:43,:234].copy()
def planned(pt,banks,pool,mode):
    _,_,_,read,B,C,field,H,learned,*_=banks
    v=pt[0];t=now()
    jobs=[pool.submit(block,v,wire(),np.ascontiguousarray(spline()[:,j:j+8]))for j in range(0,40,8)]if mode!="previous"else []
    accelerated=hasattr(read,"measure")
    if accelerated:
        from zv_engine import lift60
        ctx=compute(pt,read,pool,lift60)
    else:ctx=compute(pt,read,pool)
    x=ctx[-1]
    stop1=now()
    if mode!="previous":
        K=predwire(jobs)
        more=pool.submit(estimate_ray,x,K,H)
    if mode=="center_projected":
        items,info=policy(x,K,learned);u=items[0];success=int(not info["invalid"])
    else:
        if accelerated:b=read.forecast(x);c=read.solve(x)
        else:b=Bforecast(x,B);c=Cforecast(cdata(x),C)
        A,d=retained(ctx,b,c)
        q=predict(features(x),field)[0,0]
        a,p=action(A,d,q);success=p["valid"]
        u=map_to_tape(c["L"][:,12:]@a)
    stop2=now()
    trial=parallel_screen(pool,ctx[1],ctx[3],ctx[0][2],u)[0]
    z=trial
    if trial.any():
        small=parallel_screen(pool,ctx[1],ctx[3],ctx[0][2],trial,(.65,))[0]
        if small.any():z=small
    end=now()
    def finish():
        J=more.result()
        coeff=np.linalg.lstsq(matrix(),z.flatten(),rcond=None)[0]
        assert abs(matrix()@coeff-z.flatten()).max()<1.e-8
        base=sim(v,log=True);changed=sim(v,z,log=True)
        inc=controls(changed)-controls(base)+((J-x["W"][:,43:].reshape(234,60))@coeff).reshape(39,6)
        inc[:5]=0.
        obs,_=replay(v,controls(base)+inc)
        shift=obs-meter(base)
        assert abs(shift[:6]).max()<1.e-8
        shift[:6]=0.
        return shift,now()
    task=pool.submit(finish)if mode!="previous"else None
    return (z,task),now(),dict(integrate_ms=1000.*(stop1-t),solve_ms=1000.*(stop2-stop1),
          search_ms=1000.*(end-stop2),valid=success)
def run(s,r,i,banks,mode,worker,pool,timed=True,frozen=None):
    assert mode in MODES
    m,w,n,*_=banks;gate,nets=banks[-2:]
    a=controller(s,m,w);other=None
    if mode!="previous":
        other=controller(s,m,w,geometry=False)
        reference=reader(other,nets,"joint")
        former=a.sensor.step
        monitor=reader(a,nets,"joint",.5,reference)
    env=init_world(s,r,i,2,0)
    tap=0;cmd=[];obs=[];miss=[];dur=[];f=[];log=[];mask=[];armed=False;used=False;capture=0.
    z=np.zeros((39,6));H=np.zeros((39,12));accepted=False;begin=now()
    try:
        for k in range(64):
            due=begin+.05*k if timed else now()
            if timed and now()<due:sleep(max(0.,due-now()))
            p=env.sensed(k);obs.append(p.copy())
            for h in ((a,other)if other is not None else(a,)):
                if not k:h.start_step(p,s[0]["d"]["m0"],s[3])
                if k==19:probe(h,tap)
            if k==29:
                if frozen is not None:
                    armed=frozen["ready"];val=frozen["action"]
                else:
                    try:
                        val,stop,_=job.result(timeout=max(0.,due+.025-now())if timed else None)
                        armed=bool((not timed or max(stop,now())<=due+.025)and not any(miss))
                    except NotReady:armed=False
                if armed:
                    z=val[0];assert not z[:5].any()
                    a.ctrl.pi.preview[29:63]+=z[5:];used=bool(z.any())
            # u30 is committed at k29. A mean-interval observer first depends on it at k30.
            if k==30 and other is not None:
                if frozen is not None:
                    accepted=frozen["correction"]
                    if accepted:H=frozen["action"][1]
                elif used:
                    try:
                        message,tick=val[1].result(timeout=max(0.,due+.025-now())if timed else None)
                        accepted=bool((not timed or max(tick,now())<=due+.025)and not any(miss))
                        if accepted:H=message
                    except NotReady:accepted=False
                if not accepted:a.sensor.step=former
                assert not H[:6].any()
            pack=[h.ctrl.pi for h in ((a,other)if other is not None else(a,))]
            old=[(t.integral,t.previous_error)for t in pack]
            if other is not None:
                u0=other.step(k,p if k<25 else p-H[k-25])[0]
            u,_,signal,clipped=a.step(k,p);cmd.append(u.copy())
            if other is not None:
                if k<30 or accepted:np.testing.assert_array_equal(monitor[-1][2],u)
                if k<30:np.testing.assert_array_equal(u,u0)
            if k==18:
                tap=2*int(request(state(a,obs,cmd),gate)[0][-1])if frozen is None else frozen["tap"]
            if k==24:
                cut=due
                if frozen is None:
                    pt=packet(a,state(a,obs,cmd),n,hasattr(n,"measure"))
                    capture=1000.*(now()-due)
                    job=worker.submit(planned,pt,banks,pool,mode)
            end=now();over=bool(timed and end>due+.05)if frozen is None else frozen["miss"][k]
            if over:
                if k==18:tap=0
                for h,t in zip(pack,old):
                    h.committed=h.last.copy();h.integral,h.previous_error=t
            miss.append(over);dur.append(1000.*(end-due));log.append(env.advance(k,u))
            f.append(signal);mask.append(clipped and not over)
    finally:env.reset_parameters()
    value,_=report(a,log,f,mask,cmd)
    if frozen is not None:return value,np.stack(cmd)
    requested,finish,cost=job.result()
    stop_h=requested[1].result()[1]if other is not None else finish
    plan=dict(action=(z.copy(),H.copy()),tap=tap,ready=armed,miss=miss,correction=accepted)
    notes=dict(**cost,ready=int(armed),used=int(used),probe=int(tap>0),misses=sum(miss),peak_ms=max(dur),
         correction=int(accepted),correction_ms=1000.*(stop_h-cut),capture_ms=capture,plan_ms=1000.*(finish-cut),proposed=int(requested[0].any()),cut18=dur[18],cut24=dur[24],cut29=dur[29])
    return plan,notes,value,np.stack(cmd)
