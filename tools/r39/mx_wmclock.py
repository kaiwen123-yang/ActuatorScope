"""Primary and late controller dispatch under the D57 software clock, never a hardware test."""
from wm_clock import (CLOCK,now,run,setup,ThreadPoolExecutor,controller,init_world,report,
        np,play,sw_sample,plant)
from mx_wmtrial import (ROOTS,GRID,OPTIONS,DIR,verify,result,export,Task,Path,sys,os,json,tag,joint_contact)
from mx_flow import free_gpu
from wm_joint import first_choice
from mx_wgstart import prefix
SEED=63431
MODES=("primary","late_risk")
CASES=((4250032,2),(4250032,46),(4250032,54))
F=CLOCK+("mx_wmtrial.py","mx_wmclock.py",DIR/"wmtrial/summary/done.json",
       *tuple(DIR/"wmtrial"/(q+tag(r,i))/"done.json"for r,i in GRID for q in ("","x")))
def select():
    rng=np.random.default_rng(SEED)
    first=[(r,int(i))for r in ROOTS for j in range(4)for i in rng.choice(np.arange(j,72,4),6,False)]
    extra=[];info={}
    for r,i in GRID:
        name=tag(r,i)
        d=np.load(verify(DIR/"wmtrial"/name)/"planned.npz")
        y=np.load(verify(DIR/"wmtrial"/("x"+name))/"scored.npz")["y"]
        status=joint_contact(y,y[:,:,:1])
        active=d["u"][0,OPTIONS.index("primary")].any()
        if active and (r,i)not in first:extra.append((r,i))
        for mode in MODES:
            k=OPTIONS.index(mode)
            info[r,i,mode]=dict(u=d["u"][0,k],z=d["z"][0,k],score=y[0,0,k],
                       joint=int(status["joint"][:,:,k].all()),large=int((status["joint"][:,:,k]&(y[:,:,0,1]-y[:,:,k,1]>.01)).all()))
    jobs=[]
    for group,order in (("random",first),("eligible_extra",extra),("prior_case",CASES)):
        for j in rng.permutation(len(order)):
            r,i=order[j];jobs.append((group,r,i,tuple(rng.permutation(MODES))))
    assert len(first)==len(set(first))==48
    return jobs,info
def reconstruct(s,m,w,r,i,u,z,skip):
    if not skip.any():return play(s,m,w,r,i,u,z)
    # A missed low-level update keeps the last command and restores the PI state as in run().
    a=controller(s,m,w);env=init_world(s,r,i,2)
    v=[];cmd=[];sig=[];hit=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            p=a.ctrl.pi;old=p.integral,p.previous_error
            if k==17:p.preview[17:63]+=u[3:]
            if k==29:p.preview[29:63]+=z[5:]
            x,_,f,clipped=a.step(k,y)
            if skip[k]:p.committed=x.copy();p.integral,p.previous_error=old
            v.append(env.advance(k,x));cmd.append(x);sig.append(f);hit.append(clipped and not skip[k])
    finally:env.reset_parameters()
    return report(a,v,sig,hit,cmd)[0],np.stack(cmd)
def execute(out):
    jobs,frozen=select()
    start=now();banks=setup();load=1000.*(now()-start)
    m,w=banks[:2]
    cold=[];rows=[];replay=[];tapes=[];evidence=[]
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(18)as pool:
        for r,i in ((4250009,1),(4250032,46)):
            s=sw_sample(r,i)
            t,y,wire,u,z,miss=run(s,r,i,banks,worker,pool,False)
            a,d=prefix(s,r,i,m,w);pred=first_choice(a,d,banks[2],banks[3])[0]
            cold.append(dict(root=r,parent=i,early=t["early_ms"],late=t["late_ms"],
                     gap=float(abs(u-pred["primary"]).max())))
            assert cold[-1]["gap"]<1.e-9
        for group,r,i,modes in jobs:
            s=sw_sample(r,i);base,_=play(s,m,w,r,i,np.zeros((49,6)))
            for rank,mode in enumerate(modes):
                available=free_gpu()
                t,y,wire,u,z,miss=run(s,r,i,banks,worker,pool,True,mode)
                Y,X=reconstruct(s,m,w,r,i,u,z,miss)
                replay.append(max(float(abs(Y-y).max()),float(abs(X-wire).max())))
                delta=y-base;status=joint_contact(y,base)
                active=bool((u.any()or z.any())and not t["misses"])
                ref=frozen.get((r,i,mode))
                together=bool(ref is not None and ref["joint"]and status["joint"]and active)
                good=int(status["joint"]and active)
                raw=-delta[1]
                changed="";error="";full="";large=""
                if ref is not None:
                    full=ref["joint"];large=ref["large"]
                    if t["second_ready"]and (mode=="late_risk"or t["first_ready"])and not t["misses"]:
                        changed=max(abs(u-ref["u"]).max(),abs(z-ref["z"]).max())
                        error=float(abs(y-ref["score"]).max())
                rows.append(dict(group=group,root=r,parent=i,method=mode,rank=rank,free_mb=available,
                      **t,issued=int(active),task=int(active and status["task"]),joint=good,large=int(good and raw>.01),
                      over5=int(status["over5"]),gain_N=raw,offline12=full,large12=large,also12=int(together),
                      move_error_rad=changed,score_gap=error))
                tapes.append(np.r_[u.ravel(),z.ravel()]);evidence.append(miss)
            plant.robot.cache_clear()
            print(r,i,len(rows),max(replay),flush=True)
    assert max(replay)<1.e-7
    stats=[]
    for g in ("random","eligible_extra","prior_case"):
        for mode in MODES:
            subset=[v for v in rows if v["group"]==g and v["method"]==mode]
            if not subset:continue
            col=lambda k:np.array([r[k]for r in subset])
            deltas=[r["move_error_rad"]for r in subset if r["move_error_rad"]!=""]
            stats.append(dict(group=g,method=mode,n=len(subset),ticks=64*len(subset),
                **{k:int(col(k).sum())for k in ("first_ready","second_ready","proposed","applied","probe","late","solver",
                       "issued","task","joint","large","over5","misses","also12")},
                early_p50=np.median(col("early_ms")),early_p95=np.quantile(col("early_ms"),.95),
                late_p50=np.median(col("late_ms")),late_p95=np.quantile(col("late_ms"),.95),
                max_tick_ms=col("max_ms").max(),comparable=len(deltas),max_action_diff_rad=max(deltas,default=0.)))
    export(out/"timing.csv",stats);export(out/"details.csv",rows);export(out/"warm.csv",cold)
    np.savez(out/"actions.npz",commands=tapes,misses=evidence)
    result(dict(n=len(jobs),replays=len(replay),maxgap=max(replay),measurements=len(rows),seed=SEED,
               initial_ms=load,ticks=len(rows)*64,misses=sum(x["misses"]for x in rows)))
def plan():return {"clock":Task("mx_wmclock.py",files=F,cpu=21,gpu=8200)}
if __name__=="__main__":execute(Path(os.environ["MX_OUT"]))
