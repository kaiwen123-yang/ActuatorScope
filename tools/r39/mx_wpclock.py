"""Same policy and cut-offs as WM, but distribute geometric expansion across 11 earlier ticks."""
from wm_clock import (np,controller,init_world,report,now,sleep,NotReady,early_source,state,early,packet,late)
from mx_wmclock import F,select,Task,Path,os,execute,setup,sw_sample
from dx_horizon import anchor,expansion_by_stamp
from mx_flow import DIR,verify
from types import FunctionType
STAMPS=np.unique(np.r_[15,np.arange(15,64,5),63])
NEAREST=np.argmin(abs(STAMPS-np.arange(15,64)[:,None]),axis=1)
def run(s,r,i,banks,worker,pool,timed=True,mode="primary"):
    assert mode in ("primary","late_risk")
    m,w,nets,coefficient,engine,field=banks
    a=controller(s,m,w);env=init_world(s,r,i,2,0)
    commands=[];signal=[];clips=[];log=[];obs=[];elapsed=[];miss=[];accepted=[False,False]
    u=np.zeros((49,6));z=np.zeros((39,6))
    geometry=[]
    begin=now()
    try:
        for k in range(64):
            due=begin+.05*k if timed else now()
            if timed and due>now():sleep(max(0.,due-now()))
            y=env.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if mode=="primary"and 1<=k<=len(STAMPS):
                # Build one expansion per tick from reference poses available since k=0.
                geometry.append(anchor(a.ref["qr"][STAMPS[k-1]]))
                if k==len(STAMPS):co=np.ascontiguousarray(np.stack(geometry)[NEAREST])
            pi=a.ctrl.pi;old=pi.integral,pi.previous_error
            if k==29 or (k==17 and mode=="primary"):
                index=int(k==29)
                try:
                    qv,stop,*_=jobs[index].result(timeout=max(0.,due+.025-now())if timed else None)
                    ready=bool(not timed or max(stop,now())<=due+.025)
                except NotReady:ready=False
                if ready and not any(miss):
                    if k==17:
                        u=qv.copy()
                        assert not u[:3].any()
                        pi.preview[17:63]+=u[3:]
                    else:
                        z=qv.copy()
                        assert not z[:5].any()
                        pi.preview[29:63]+=z[5:]
                    accepted[index]=True
            cmd,_,f,clip=a.step(k,y);commands.append(cmd.copy())
            if k==14:
                first=due
                if mode=="primary":
                    pre=early_source(a,state(a,obs,commands),nets,coefficient,co)
                    jobs=[worker.submit(early,pre,pool)]
                else:jobs=[None]
            if k==24:
                second=due
                pre=packet(a,state(a,obs,commands),engine,True)
                jobs.append(worker.submit(late,pre,engine,field,u.copy(),pool))
            at=now();over=timed and at>due+.05
            if over:
                pi.committed=cmd.copy();pi.integral,pi.previous_error=old
            elapsed.append(1000.*(at-due));miss.append(over)
            signal.append(f);clips.append(clip and not over);log.append(env.advance(k,cmd))
    finally:env.reset_parameters()
    out,_=report(a,log,signal,clips,commands);wire=np.stack(commands)
    U,tc,explore,t1,t2=jobs[0].result()if mode=="primary"else (u,first,0,first,first)
    Z,td,solver,t3,t4=jobs[1].result()
    details=dict(early_ms=1000.*(tc-first),early_solve_ms=1000.*(t2-t1),late_ms=1000.*(td-second),
       late_solve_ms=1000.*(t4-t3),first_ready=int(accepted[0]),second_ready=int(accepted[1]),
       proposed=int(U.any()),applied=int(u.any()),probe=int(explore and u.any()),
       late=int(z.any()),solver=solver,misses=sum(miss),max_ms=max(elapsed),cut14=elapsed[14],cut24=elapsed[24])
    assert abs(u[10:]+z).max()<=.005001
    return details,out,wire,u,z,np.array(miss)
def equivalent():
    # Check the exact table preparation using only the pre-existing control target.
    from mx_wgstart import prefix
    from wg_paths import load_control,weigh
    s=sw_sample(4250009,1)
    a,d=prefix(s,4250009,1,load_control(["fuse"]),weigh()[0][0])
    original=expansion_by_stamp(a.ref,15)
    split=np.ascontiguousarray(np.stack([anchor(a.ref["qr"][j])for j in STAMPS])[NEAREST])
    np.testing.assert_array_equal(original,split)
    return float(abs(original-split).max())
def plan():
    return {"clock":Task("mx_wpclock.py",cpu=21,gpu=8200,files=F+("mx_wmclock.py","dx_horizon.py",DIR/"wmclock/clock/done.json"))}
if __name__=="__main__":
    print("table difference",equivalent(),flush=True)
    # Reuse identical sample selection, order, scoring, warmup and low-level replay checks.
    measure=FunctionType(execute.__code__,dict(execute.__globals__,run=run))
    measure(Path(os.environ["MX_OUT"]))
