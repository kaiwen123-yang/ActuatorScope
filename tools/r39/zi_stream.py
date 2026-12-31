"""Pipelined start. All three pre-observers are driven from the measured prefix at the original clock."""
from zi_preview import *
from time import perf_counter as now,sleep
from concurrent.futures import TimeoutError as Miss
from zx_joint import Bforecast
from zk_solve import belief
from zz_clock import joint_contact
def prior_job(clones,obs,cmd,engine,pool):
    z=proposals(clones,obs,cmd,engine,None,pool,device=True,lags=(1,))[:,0]
    return z,now()
def screen_job(first,pt,engine,pool,choice):
    z,when=first.result()
    b,model,past=post_forecast(pt,engine,True,pool)
    u=parallel_screen(pool,b,model,past,z[choice])[0]
    return u,when,now()
class PacketPosterior:
    def __init__(self,b):self.b=b
    def measure(self,d):return self.b
def timed(s,r,i,bundle,posterior,mode,worker,pool,pace=True):
    m,w,gate,engine,_=bundle
    a=controller(s,m,w);actors=[clone(s,m,w)for k in HYP];world=init_world(s,r,i,2)
    obs=[];cmd=[];log=[];mask=[];sig=[];tap=0;ready=used=False;late=[];elapsed=[]
    z=np.zeros((39,6))
    start=now()
    try:
        for k in range(64):
            due=start+.05*k if pace else now()
            if due>now():sleep(max(0.,due-now()))
            y=world.sensed(k);obs.append(y.copy())
            group=[a,*actors]if k<20 else [a]
            if k==0:
                for ag in group:ag.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:
                for ag in group:probe(ag,tap)
            if k==25:
                try:
                    value,when,done=job.result(timeout=max(0.,due+.025-now())if pace else None)
                    ready=bool(not pace or max(now(),done)<=due+.025)
                except Miss:ready=False
                if ready and not any(late)and value.any():
                    assert not value[0].any()
                    z=value.copy();a.ctrl.pi.preview[25:63]=anchor[1:]+z[1:];used=True
            records=[]
            for ag in group:
                p=ag.ctrl.pi;old=p.integral,p.previous_error
                u,f,h,hit=ag.step(k,y)
                records.append((p,old,u))
                if ag is a:
                    cmd.append(u.copy());signal=h;clipped=hit
                else:np.testing.assert_array_equal(u,cmd[-1])
            if k==18:tap=2*int(request(state(a,obs,cmd),gate)[0][-1])
            if k==19:
                cut=due
                first=worker.submit(prior_job,actors,list(obs),list(cmd),engine,pool)
            if k==24:
                measure=due
                # The actual state is detached on the lower thread. The pre-worker never shares its CUDA buffers.
                anchor=a.ctrl.pi.preview[24:63].copy()
                d=state(a,obs,cmd);mu=belief(d,posterior)
                pt=packet(a,d,PacketPosterior(mu),True)
                chosen=identify(mu[0])if mode=="pre1"else 0
                job=worker.submit(screen_job,first,pt,engine,pool,chosen)
            at=now();miss=bool(pace and at>due+.05)
            if miss:
                for p,old,u in records:
                    p.committed=u.copy();p.integral,p.previous_error=old
                if used:a.ctrl.pi.preview[24:63]=anchor;used=False
            late.append(miss);elapsed.append(1000.*(at-due))
            sig.append(signal);mask.append(clipped and not miss);log.append(world.advance(k,cmd[-1]))
    finally:world.reset_parameters()
    suggestion,when,done=job.result()
    result,_=report(a,log,sig,mask,cmd)
    return dict(mode=mode,tap=tap,chosen=chosen,ready=int(ready),active=int(used),misses=sum(late),
          total_ms=(done-cut)*1000.,candidate_ms=(when-cut)*1000.,tail_ms=(done-measure)*1000.,
          post_ms=(done-max(when,measure))*1000.,max_tick=max(elapsed),cut_ms=elapsed[24],
          prefix_tick=max(elapsed[:20])),result,z,np.stack(cmd),suggestion
