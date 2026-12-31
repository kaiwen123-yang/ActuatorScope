"""Software clock for the two in-flight decisions. No timer ever ends a training or evaluation job."""
from concurrent.futures import ThreadPoolExecutor,TimeoutError as NotReady
from types import SimpleNamespace
from time import perf_counter as now,sleep
from wm_joint import (FILES,single,load,load_field,revise,coefficient,distinguish,separation,np,
             bounded)
from wa_solver import retained
from wg_paths import basis,unit,norm
from dx_phase import NOISE
from mx_wdtrial import inputs
from zj_risk import smaller
from wa_train import predict
from wg_paths import (T,controller,init_world,report,bundle,scenarios,model,flags,support,feasible,
                      aim,replay_horizon,sw_sample,weigh,load_control,play,plant,RATIOS)
from wg_world import expansion_by_stamp,kernel
from zz_clock import (Integrated,parallel_screen,compute,packet,lift60,state,torch,all_steps,TF)
from zk_solve import kernel as late_kernel
from wa_solver import action
from zx_joint import map_to_tape
from mx_core import Geometry
from mx_flow import DIR
CLOCK=tuple(dict.fromkeys(FILES+TF+("wm_clock.py","zz_clock.py","mx_core.py","zv_fast.py","zv_engine.py")))
def setup():
    kernel("fuse");late_kernel();all_steps()
    torch.set_num_threads(1)
    return load_control(["fuse"]),weigh()[0][0],load("joint"),coefficient(),Integrated(),load_field("joint")
def early_source(a,d,nets,coef,co):
    mu,_=single(d,nets)
    raw=model(a,d,mu,co=co);posterior=model(a,d,revise(d,mu,coef),co=co)
    ref=dict(qr=a.ref["qr"].copy(),start=a.ref["start"].copy())
    return (a.geom.q0.copy(),ref,d,scenarios(raw),scenarios(posterior))
def sweep(w,j,detail):
    q=replay_horizon(dict(w,basis=np.ascontiguousarray(basis()[:,j:j+8])),tangent=True,trace=detail)
    return q
def evidence(a,d,bank,derivatives):
    indices=(0,3,4)
    V=[];H=[];U=[]
    for j in indices:
        U.append(unit(aim(a,d,[bank[j]],span="late").ravel()))
        parts=derivatives[j]
        V.append((parts[0]["history"][300:500:50,12:18]/NOISE[6:]).ravel())
        H.append(np.hstack([(y["series"][300:500:50,3:9]/NOISE[None,6:,None]).reshape(-1,48)for y in parts]))
    pairs=((0,1),(0,2),(1,2))
    W=np.array([norm(U[i]-U[j])**2 for i,j in pairs])
    if W.sum()<1.e-10:return None,0.,None
    W/=W.sum()
    def reward(v):
        return sum(w*np.log1p(np.mean((v[i]-v[j])**2))for w,(i,j)in zip(W,pairs))
    g=0.
    for w,(i,j)in zip(W,pairs):
        delta=V[i]-V[j]
        g=g+w*2.*delta@(H[i]-H[j])/(len(delta)+delta@delta)
    return g,reward(V),reward
def gain(w,z,y,past):
    v=replay_horizon(w,z)
    delta=flags(v["y"],y,past)
    return -delta[1]if feasible(delta)else 0.
def early(source,pool):
    q,ref,d,prior,post=source
    jobs=[[pool.submit(sweep,w,k,i in (0,3,4))for k in (0,8)]for i,w in enumerate(post)]
    a=SimpleNamespace(geom=Geometry(q),ref=ref)
    past=support(a,d)
    derivatives=[[e.result()for e in h]for h in jobs]
    bank=[dict(w=w,y=m[0]["y"],g=np.hstack([z["g"]for z in m]))for w,m in zip(post,derivatives)]
    at=now()
    g,b0,evaluate=evidence(a,d,bank,derivatives)
    rays=[aim(a,d,bank),aim(a,d,bank,reward=g,weight=.90)]
    t=now();ratios=np.asarray(RATIOS);V=np.stack(rays)[:,None]*ratios[None,:,None,None]
    L=V.shape[1]
    candidates=V.reshape(-1,49,6)
    def submit(b,j):
        return pool.submit(gain,b["w"],candidates[j],b["y"],past)
    first=[submit(bank[0],j)for j in range(2*L)]
    val=np.array([x.result()for x in first])
    if np.all(val<=.01):return np.zeros((49,6)),now(),0,at,t
    # Use the central prediction only as an upper bound. A criterion passing the threshold still
    # has to pass every scenario. If an informative trial could win, retain the full task baseline.
    mask=val>.01
    if mask[L:].any():mask[:L]=val[:L]>0.
    val[~mask]=0.
    jobs=[(j,submit(b,j))for j in np.flatnonzero(mask)for b in bank[1:]]
    for j,o in jobs:val[j]=min(val[j],o.result())
    val=val.reshape(2,L);best=val.max(1)
    sel=V[np.arange(2),val.argmax(1)]
    sel[best<=0.]=0.
    if np.all(best<=.01):return np.zeros((49,6)),now(),0,at,t
    def confirm(w,z):
        return gain(w,z,replay_horizon(w)["y"],past)
    jobs=[(j,pool.submit(confirm,w,sel[j]))for j in range(2)if best[j]>.01 for w in prior]
    for j,o in jobs:best[j]=min(best[j],o.result())
    trigger=False
    if best[1]>.01 and best[1]>=best[0] and evaluate is not None:
        def signal(j,h):return (replay_horizon(post[h],sel[j],trace=True)["history"][300:500:50,12:18]/NOISE[6:]).ravel()
        x=[[pool.submit(signal,j,h)for h in (0,3,4)]for j in range(2)]
        z=[evaluate([m.result()for m in row])for row in x]
        trigger=bool(z[1]>max(z[0],b0)+1.e-7)
    u=sel[1]if trigger else sel[0]if best[0]>.01 else np.zeros((49,6))
    return u,now(),int(trigger),at,t
def late(pt,eng,field,early_action,pool):
    ctx=compute(pt,eng,pool,lift60);x=ctx[-1];t0=now()
    b=eng.forecast(x);c=eng.solve(x)
    A,d=retained(ctx,b,c)
    q=predict(inputs(x),field)[0,0]
    v,info=action(A,d,q)
    u=map_to_tape(c["L"][:,12:]@v);t1=now()
    base=parallel_screen(pool,ctx[1],ctx[3],ctx[0][2],u)[0]
    z=bounded(ctx,smaller(ctx,base,.65),early_action)
    return z,now(),info["valid"],t0,t1
def run(s,r,i,banks,worker,pool,timed=True,mode="primary"):
    assert mode in ("primary","late_risk")
    m,w,nets,coefficient,engine,field=banks
    a=controller(s,m,w);env=init_world(s,r,i,2,0)
    commands=[];signal=[];clips=[];log=[];obs=[];elapsed=[];miss=[];accepted=[False,False]
    u=np.zeros((49,6));z=np.zeros((39,6))
    begin=now()
    try:
        for k in range(64):
            due=begin+.05*k if timed else now()
            if timed and due>now():sleep(max(0.,due-now()))
            y=env.sensed(k);obs.append(y.copy())
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==4 and mode=="primary":co=expansion_by_stamp(a.ref,15)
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
