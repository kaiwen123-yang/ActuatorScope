"""Two exact menu recipes prepared from the k=19 packet in parallel, one late decision at k=24."""
from mx_ofpick import *
from nr_fast import native,moment,terms_fn
from kv_bank import seal,reading
from jx_episode import clip_command
from concurrent.futures import ThreadPoolExecutor,TimeoutError as Expired
from time import perf_counter
RTFILES=P_INPUT+("of_live.py","nr_live.py","nr_fast.py","nr_terms.cpp","mx_ofpick.py","kv_bank.py","jx_episode.py",DIR/"ofpick/summary/done.json")
SLOTS=(0,OPTIONS.index("full"),OPTIONS.index("local"))
POOL_SIZE=14
def assembled(pkt,b,h,at,mv,fb,gain,table):
    base=pkt[1];tr=[];vals=[];terms=[];cross=[]
    for r in dict.fromkeys([3*h,3*h+1,3*h+2,0,3,6]):
        w=b[r]["estimate"];features=[];branches=[];cache={}
        for k,(z,f)in enumerate(zip(mv,fb)):
            key=z.tobytes()+f.tobytes()
            if key not in cache:cache[key]=table[r,k]
            res=cache[key];wave=res["history"];value=extend(res["y"],base)
            if not k:x0=wave;v0=value
            a=native(x0,wave,np.ascontiguousarray(base[1][1:]))
            if r//3==h:features.append(a)
            if r==3*h:tr.append(moment(wave,w["inputs"][4]));vals.append(value)
            if not r%3:
                branches.append(np.column_stack((v0[6:18],v0[18:30],value[6:18]-v0[6:18],
                                                   value[18:30]-v0[18:30],a[:,:10])))
        if r//3==h:terms.append(features)
        if not r%3:cross.append((r,branches))
    return dict(moves=mv,feedback=fb,gain=gain,trace=np.stack(tr),values=np.stack(vals),obs=at[0],
            hidden=at[1],hyp=h,prior=base[0],past=base[1],features=np.stack(terms,1),
            counter=np.stack([v for j,v in sorted(cross)],1))
def plan_early(pkt,kernel,rate,q0,qr,pool):
    cut,pref,_=pkt
    t0=perf_counter()
    ws=[v for g in HYPOTHESES for v in candidates(cut,kernel,rate,g)]
    basis0=np.ascontiguousarray(np.eye(44)[:,4:])
    tangent=[pool.submit(linearise,dict(v,basis=np.ascontiguousarray(basis0[:,j:j+8])))for v in ws for j in range(0,40,8)]
    def slope(v):return slopes([dict(estimate=v)])[0]["feedback"]
    gain_deriv=[pool.submit(slope,v)for v in ws]
    geo=Geometry(q0)
    b=[]
    for j in range(9):
        z=[p.result()for p in tangent[5*j:5*j+5]]
        b.append(dict(z[0],G=np.concatenate([u["G"]for u in z],-1),feedback=gain_deriv[j].result()))
    scale=motion_scales(dict(y=b[0]["output"]))[:6];proj=basis(geo,qr,scale)
    t1=perf_counter()
    blank=[pool.submit(replay_horizon,w,None,False,True)for w in ws]
    refs=[extend(q["output"],pref)for q in b]
    def replay_one(r,move,f):
        w=ws[r]
        p,m,c,*rest=w["inputs"]
        assert c[0]==BASE[0]and c[1]==BASE[1]
        ctrl=c.copy();ctrl[:2]+=f
        return replay_horizon(dict(w,inputs=(p,m,ctrl,*rest),fn=loop()),move,trace=True)
    def attempt(idx,ray,alpha):
        p,t,f=ray
        a=np.zeros((44,6));a[5:]=(p+t)*alpha;f=f*alpha
        table={};gain=np.inf
        if max(abs(p+t).max(),abs(ray[2]).max())<=1.e-10:return None
        for r in idx:
            v=replay_one(r,a,f)
            y=extend(v["y"],pref)
            if not qualifies(y,refs[r]):return None
            table[r]=v
            gain=min(gain,float(refs[r][1]-y[1]))
        return a,f,gain,table
    rows=[]
    for h in range(3):
        for mode,n in (("full",5),("local",3)):
            ctx=chosen_set(b,h,n)
            idx=(0,3,6,3*h+1,3*h+2)if n==5 else (3*h,3*h+1,3*h+2)
            rows.append((idx,pool.submit(direction,ctx,pref,proj,scale,mode,3.,1.,1.65)))
    trials=[]
    for idx,future in rows:
        ray=future.result()
        trials.append([pool.submit(attempt,idx,ray,ratio)for ratio in FD_RATIOS])
    t2=perf_counter()
    packets=[];waiting=[]
    for h in range(3):
        mv=np.zeros((3,44,6));fb=np.zeros((3,2));gain=np.zeros(3)
        idx=tuple(dict.fromkeys([3*h,3*h+1,3*h+2,0,3,6]))
        table={(r,0):blank[r].result()for r in idx}
        for k in (1,2):
            jobs=trials[2*h+k-1]
            best=max((p.result()for p in jobs if p.result()is not None),key=lambda q:q[2],default=None)
            if best:
                mv[k],fb[k],gain[k],cache=best
                for r in idx:
                    if r in cache:table[r,k]=cache[r]
                    else:waiting.append((table,r,k,pool.submit(replay_one,r,mv[k],fb[k])))
            else:
                for r in idx:table[r,k]=table[r,0]
            jobs.clear()
        packets.append((h,mv,fb,gain,table))
    for table,r,k,future in waiting:table[r,k]=future.result()
    data=[assembled(pkt,b,h,pkt[2],mv,fb,gain,table)for h,mv,fb,gain,table in packets]
    t3=perf_counter()
    return data,np.diff([t0,t1,t2,t3])*1000.,t3
def live_models():
    cut=json.loads((verify(DIR/"ofcompare/summary")/"result.json").read_text())["cuts"]["drive"]
    nets=[read_net("drive",s)for s in WSEED]
    return nets,nets[0][1]["cut"],np.array(cut)
def late(d,at,models):
    v={k:np.asarray(x)[None]for k,x in d.items()}
    v.update(obs=at[0][None],hidden=at[1][None])
    p=predict_w(v,models[0])
    cost=appraise(p,v["gain"],*models[1:],"drive")[0]
    ok=d["gain"]>0.
    return int(np.where(ok,cost,np.inf).argmin())if ok.any()else 0
def apply(a,y,prior,u,signal,move,fb):
    # The packet and estimator have already advanced once. Recompute only the next committed action.
    ctrl=a.ctrl;p=ctrl.pi;ref=a.ref
    assert p.step==25 and np.array_equal(p.last,u)
    p.ki,p.lateral=map(float,BASE+fb)
    err=signal-ref["request"][1200,3]
    p.integral=float(np.clip(.992*prior[0]+np.clip(p.ki*err,-.38,.38),-2.8,2.8))
    p.preview[24:63]+=move[5:]
    point=a.geom.terms(y[:6])[4]
    raw=p.preview[24]+ref["axis"][25]*p.integral
    raw+=p.lateral*(ref["map"][:,:2]@(ref["request"][1200,:2]-point[:2]))
    g=1.+.7*np.sign(ctrl.adjust)*max(abs(ctrl.adjust)-.055,0.)
    raw+=np.clip((1./g-1.)*ctrl.offset[25],-.018,.018)
    p.committed,flag=clip_command(raw,u,ref["q"])
    return flag
def run_live(sample,m,w,models,seed,i,worker,pool,timed=True):
    env=init_world(sample,seed,i,2);a=controller(sample,m,w)
    cmd=[];trace=[];sensors=[];masks=[];flags=[];clock=[];est=[]
    chosen=0;ready=False;late_ms=0.;wait_ms=0.;plan=None
    move=np.zeros((44,6));fb=np.zeros(2);active=False
    start=perf_counter()
    try:
        for k in range(64):
            due=start+.05*k if timed else perf_counter()
            gap=due-perf_counter()
            if gap>0.:time.sleep(gap)
            t=perf_counter();y=env.sensed(k)
            if k==0:a.start_step(y,sample[0]["d"]["m0"],sample[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            p=a.ctrl.pi;old=p.integral,p.previous_error
            u,f,s,clip=a.step(k,y)
            if k==19:
                cut=due
                job=worker.submit(plan_early,seal(a),m[1]["fuse"],m[3],a.geom.q0.copy(),a.ref["qr"][25:].copy(),pool)
            if k==24:
                h=a.infer(m[2]);t0=perf_counter()
                try:
                    plan=job.result(timeout=max(0.,due+.025-t0)if timed else None)
                    ready=not timed or (plan[-1]<=due+.025 and perf_counter()<=due+.025)
                except Expired:ready=False
                wait_ms=(perf_counter()-t0)*1000.
                if ready and not any(masks):
                    pick=perf_counter();d=plan[0][h]
                    chosen=late(d,reading(a),models)
                    if chosen:
                        move=d["moves"][chosen];fb=d["feedback"][chosen]
                        clip=apply(a,y,old,u,s,move,fb);active=True
                    late_ms=(perf_counter()-pick)*1000.
            end=perf_counter()
            miss=timed and end>due+.05
            if miss:
                p.committed=u.copy();p.integral,p.previous_error=old
                if active:
                    p.preview[24:63]-=move[5:];p.ki,p.lateral=map(float,BASE);active=False
            cmd.append(u);est.append(f);trace.append(env.advance(k,u));sensors.append(s);masks.append(miss);flags.append(clip and not miss)
            clock.append([(end-due)*1000.,(t-due)*1000.])
    finally:env.reset_parameters()
    plan=job.result()
    v=np.vstack(trace);cmd=np.stack(cmd)
    assert abs(np.diff(cmd,axis=0)).max()<.02500001 and abs(cmd-a.ref["q"]).max()<.12000001
    out=evaluate_contact(a.ref,(v,np.array(sensors),np.r_[False,flags[:-1]],np.zeros(64),cmd))
    return dict(y=np.r_[out,rms(np.array(est)-v[::50,50])],cmd=cmd,steps=np.stack(clock),mask=np.array(masks),
        flags=np.array([ready,chosen,active,h,(plan[-1]-cut)*1000.,late_ms,wait_ms]),stages=plan[1],
        gain=plan[0][h]["gain"],edits=plan[0][h]["moves"],feedback=plan[0][h]["feedback"])
