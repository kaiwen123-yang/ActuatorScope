"""Two vs three precomputed directions. One legal late decision in a real software loop."""
import numpy as np,time,os,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Expired
from mx_qxarena import (load_control,weigh,init_world,sw_sample,controller,execute_now,ensemble,plant,
    forecast,metrics,choose,DIR,Task,verify,result,ROOTS,label,INIT,FILES)
from mx_qxmenu import (common,solve_grid,evaluate_ray,direction,search,basis,slopes,
                        motion_scales,policy_trace,seal,loop,all_steps,worlds)
from mx_core import Geometry
from dx_hnoise import linearise
from of_live import apply,BASE
from dx_contactctl import evaluate_contact,joint_contact
from qx_stats import export
clock=time.perf_counter
def first(pkt,K,rate,q0,qr,extra,pool):
    start=clock();pref=pkt[1];ws=worlds(pkt,(None,{"fuse":K},None,rate))
    # Fixed prior at k=19. Three centers for late scoring, +/- the nominal noise for the solver.
    eye=np.ascontiguousarray(np.eye(44)[:,4:])
    ids=(0,1,2,3,6)
    jobs={j:[pool.submit(linearise,dict(ws[j],basis=np.ascontiguousarray(eye[:,q:q+8])))
             for q in range(0,40,8)]for j in ids}
    ds={j:pool.submit(slopes,[dict(estimate=ws[j])])for j in ids}
    b=[None]*9
    for j in ids:
        z=[v.result()for v in jobs[j]]
        b[j]=dict(z[0],G=np.concatenate([v["G"]for v in z],-1),feedback=ds[j].result()[0]["feedback"])
    s=motion_scales(dict(y=b[0]["output"]))[:6];p=basis(Geometry(q0),qr,s)
    ctx=common(b,0);t1=clock()
    def candidate(what):
        if what=="nr":
            z,g=evaluate_ray(ctx,pref,solve_grid(ctx,pref,"smooth"))
            return z,np.zeros(2),g
        w=ctx if what=="full"else b[:3]
        return search(w,pref,direction(w,pref,p,s,what,3.,1.,1.65))[:3]
    modes=("full","local","nr")if extra else ("full","local")
    jobs=[pool.submit(candidate,k)for k in modes]
    moves=[(np.zeros((44,6)),np.zeros(2),0.)]+[v.result()for v in jobs]
    t2=clock()
    qs=[pool.submit(policy_trace,ws[j],z,f)for j in (0,3,6)for z,f,g in moves]
    tr=np.stack([q.result()[1]for q in qs]).reshape(1,3,len(moves),44,49)
    data=dict(trace=tr,prior=pref[0][None],past=pref[1][None],gain=np.array([[v[2]for v in moves]]))
    end=clock()
    return data,moves,np.diff([start,t1,t2,end])*1000,end
def episode(s,r,i,m,w,nets,extra,worker,pool,timed=True):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    log=[];sig=[];cmd=[];masks=[];flags=[];steps=[];ready=False
    chosen=0;active=False;late=0.;edit=np.zeros((44,6));fb=np.zeros(2)
    start=clock()
    try:
        for k in range(64):
            due=start+.05*k if timed else clock()
            slack=due-clock()
            if slack>0:time.sleep(slack)
            y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            p=a.ctrl.pi;prior=p.integral,p.previous_error
            u,f,z,clip=a.step(k,y)
            if k==19:
                cut=due
                job=worker.submit(first,seal(a),m[1]["fuse"],m[3],a.geom.q0.copy(),a.ref["qr"][25:].copy(),extra,pool)
            if k==24:
                h=a.infer(m[2])
                try:
                    d,moves,stage,end=job.result(timeout=max(0.,due+.025-clock())if timed else None)
                    ready=(not timed or max(clock(),end)<=due+.025)
                except Expired:ready=False
                if ready and not any(masks):
                    t=clock()
                    d.update(obs=np.stack(a.sensor.raw)[None],hidden=np.stack(a.sensor.memory)[None])
                    v,_=forecast(d,nets)
                    chosen=int(choose(metrics(d,v),d["gain"],np.array([h]),tuple(range(1,len(moves))))[0])
                    if chosen:
                        edit,fb,_=moves[chosen]
                        clip=apply(a,y,prior,u,z,edit,fb);active=True
                    late=(clock()-t)*1000
            stop=clock();miss=timed and stop>due+.05
            if miss:
                p.committed=u.copy();p.integral,p.previous_error=prior
                if active:
                    p.preview[24:63]-=edit[5:];p.ki,p.lateral=map(float,BASE);active=False
            steps.append(1000*(stop-due));masks.append(miss);cmd.append(u);sig.append(z)
            flags.append(clip and not miss);log.append(env.advance(k,u))
    finally:env.reset_parameters()
    _,_,stage,end=job.result()
    cmd=np.stack(cmd)
    y=evaluate_contact(a.ref,(np.vstack(log),np.array(sig),np.r_[False,flags[:-1]],np.zeros(64),cmd))
    assert np.max(abs(np.diff(cmd,axis=0)))<.02500001 and np.max(abs(cmd-a.ref["q"]))<.12000001
    return dict(ready=int(ready),chosen=chosen,active=int(active),misses=sum(masks),max_ms=max(steps),
            plan_ms=(end-cut)*1000.,late_ms=late,deriv_ms=stage[0],search_ms=stage[1],trace_ms=stage[2]),y,edit,fb,cmd
def bench(out):
    m=load_control(["fuse"]);w=weigh()[0][0];nets=ensemble("coupled")
    loop();all_steps();rng=np.random.default_rng(47721)
    cases=[(r,int(i))for r in ROOTS for j in range(4)for i in rng.choice(np.arange(j,72,4),3,replace=False)]
    rows=[];maxgap=0.;checked=0
    with ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(12)as pool:
        sample=sw_sample(4060032,48)
        episode(sample,4060032,48,m,w,nets,True,worker,pool,False)
        for t in rng.permutation(len(cases)):
            r,i=cases[t];s=sw_sample(r,i)
            hold=execute_now(s,m,w,r,i,np.zeros((44,6)),np.zeros(2),0,2)["y"]
            for extra in rng.permutation(2):
                d,y,z,f,c=episode(s,r,i,m,w,nets,int(extra),worker,pool)
                if not d["misses"]:
                    ref=execute_now(s,m,w,r,i,z,f,0,2)
                    maxgap=max(maxgap,float(abs(y-ref["y"]).max()),float(abs(c-ref["cmd"]).max()))
                    assert maxgap<1.e-7;checked+=1
                ok=joint_contact(y,hold)
                joint=bool(ok["joint"] and d["active"] and not d["misses"])
                rows.append(dict(root=r,parent=i,arms=int(2+extra),**d,slide_N=hold[1]-y[1],
                    task=int(ok["task"] and d["active"] and not d["misses"]),joint=int(joint),
                    large=int(joint and hold[1]-y[1]>.01),over5=int(ok["over5"])))
            plant.robot.cache_clear()
    export(out/"systems.csv",rows)
    grouped=[]
    for n in (2,3):
        a=[v for v in rows if v["arms"]==n]
        col=lambda k:np.array([s[k]for s in a])
        grouped.append(dict(arms=n,parents=len(a),ticks=len(a)*64,**{k:int(col(k).sum())for k in
            ("ready","active","misses","task","joint","large","over5")},nr=int((col("chosen")==3).sum()),
            median_ms=np.median(col("plan_ms")),p95_ms=np.quantile(col("plan_ms"),.95),
            late_max_ms=col("late_ms").max(),feedback_max_ms=col("max_ms").max()))
    export(out/"totals.csv",grouped);result(dict(checked=checked,gap=maxgap,parents=len(cases),seed=47721))
def plan():
    prereqs=tuple(DIR/"qxfit"/label("coupled",s)/"done.json" for s in INIT)
    return {"clock":Task("mx_qxclock.py",files=FILES+prereqs+("of_live.py","qx_stats.py","mx_qxarena.py"))}
if __name__=="__main__":bench(Path(os.environ["MX_OUT"]))
