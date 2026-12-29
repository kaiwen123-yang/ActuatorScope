"""Causal two-library observer and control request with a 50ms release cadence.
One request, bounded thread pool, chronological innovation updates and a common direction.
"""
from dx_jump import *
from dx_shift import SHIFTF
JCF=JFILES+SHIFTF+("dx_jointclock.py",DIR/"dxshift/weights/done.json")
TYPES_C=("physics","neural","multi","last","split","split_physics")
RATES_C=(.00035,.00012,.00004)

def next_two(g,co,tape,z,pool):
    # No shaping in candidate 0, hence identical priors and histories. Share its evaluation.
    work=[pool.submit(glance,g,co,tape,z[k,j],j,bool(k),1)for k,j in ((0,0),(0,1),(0,2),(1,1),(1,2))]
    r=[f.result()for f in work]
    return (r[:3],[r[0],r[3],r[4]])

def initial_pair(known,pool):
    q,path,rise,probe=known
    geo=Geometry(q);ref=make_ref(q,path,rise)
    u=history_commands(q,geo,probe)
    bank=templates(q,u)
    target=tip_ref(geo,ref)
    d=dict(q=q,goal=ref[LIVE::50],xyz=target[LIVE:],prepare_goal=target[:LIVE])
    co=compile_geo(d)
    priors=next_two(geo,co,u,np.zeros((2,3,67)),pool)
    return geo,ref,u,bank,d,co,priors

def two_estimates(d,packs,W=None):
    # The common direction at 650 uses the physical posterior. At 700 all received innovations
    # for the learned posterior are available, regardless of the selected action.
    out=[]
    for k in (0,1):
        fields=compact(packs[k])if W is None else encode(d,packs[k])
        z,j=decide(fields,"smooth",None if W is None else W[k])
        out.append((z,j,bool(k)))
    return out

def heading(d,co,spec,profile):
    return world_jump(d,co,spec,profile,sub=1)
def reduce_scenarios(worlds):
    pieces=[s.result()for s in worlds]
    return joint_direction(pieces,basis("hinge"))

def dispatch(geo,co,d,models,profiles,pool):
    plans=[]
    for member in models:
        spec=history_state(d,geo,co,*member)
        for profile in profiles:plans.append(pool.submit(heading,d,co,spec,profile))
    # This is queued after every required world. No circular waits.
    return pool.submit(reduce_scenarios,plans)

def verify_pair(d,co,specs,vector,pool,steps=RATES_C):
    if not np.any(vector):return EMPTY.copy(),0.,0
    controls=[EMPTY]+[size*vector for size in steps]
    jobs=[]
    for q in specs:
        for u in controls:jobs.append(pool.submit(response_jump,d,co,q,STABLE,u))
    table=np.stack([job.result()["score"]for job in jobs]).reshape(len(specs),len(controls),3,25)
    diff=table[:,1:]-table[:,:1]
    accepted=np.flatnonzero(admissible(diff).all(0))
    if not len(accepted):return EMPTY.copy(),0.,len(jobs)
    j=int(accepted[0])
    return controls[j+1],float(-diff[:,j,:,0].max()),len(jobs)

def joint_tick(known,observations,policy,W,pool,pace=True):
    assert policy in TYPES_C
    start=time.perf_counter
    t0=start()
    geo,ref,front,bank,d,co,pre=initial_pair(known,pool)
    prep=(start()-t0)*1e3
    packets=[[],[]]
    clock=[];work=[];jitter=[]
    direction=None
    scenarios=[]
    now=start()
    for t in range(9,P+1):
        scheduled=now+.050*(t-9)if pace else start()
        if pace:
            wait=scheduled-start()
            if wait>0.:time.sleep(wait)
        begin=start()
        y=observations[:t+1].copy()
        if t==9:d.update(prepare_law(geo,ref,front,bank,y[1:]))
        else:
            packs=[assimilation(y[1:],v)for v in pre]
            for k in (0,1):packets[k].append(packs[k])
            if t==12 and policy in ("split","split_physics"):
                # At t600 use the sharper library to prepare three hypothetical changes.
                # Keep the stable worlds for t650 where a newer packet is available.
                task={k:d[k]for k in ("q","base","goal","u","xyz")}
                spec=history_state(task,geo,co,*two_estimates(d,packets)[1])
                scenarios=[pool.submit(heading,task,co,spec,v)for v in FAMILY1[1:]]
            if t==13 and policy!="last":
                models=two_estimates(d,packets)
                laws=FAMILY1 if policy=="multi"else (STABLE,)
                # Copy only causal task variables into the concurrent direction computation.
                task={k:d[k]for k in ("q","base","goal","u","xyz")}
                if scenarios:
                    for m in models:
                        s=history_state(task,geo,co,*m)
                        scenarios.append(pool.submit(heading,task,co,s,STABLE))
                    direction=pool.submit(reduce_scenarios,scenarios)
                else:direction=dispatch(geo,co,task,models,laws,pool)
            if t<P:
                z=np.stack([np.stack([a["z"]for a in v])for v in packs])
                pre=next_two(geo,co,d["u"][:t+1],z,pool)
            else:
                d["obs"]=y
                updated=two_estimates(d,packets,None if policy in ("physics","split_physics")else W)
                if direction is None:direction=dispatch(geo,co,d,updated,(STABLE,),pool)
                worlds=[history_state(d,geo,co,*m)for m in updated]
                vector,margin=direction.result()
                ready=start()
                action,merit,count=verify_pair(d,co,worlds,vector,pool)
                # Command table assembly on the request path. Low-level feedback remains mathematical.
                command=np.ascontiguousarray(d["base"]+action)
                assert np.isfinite(command).all()and abs(action).max()<=.001
        end=start()
        clock.append(1000.*(end-scheduled));work.append(1000.*(end-begin));jitter.append(1000.*(begin-scheduled))
    late=max(clock)>50.
    return dict(action=action,issued=EMPTY.copy()if late else action.copy(),ms=np.r_[prep,clock],
                work=np.array(work),jitter=np.array(jitter),late=late,margin=margin,checks=count,
                ready_ms=(ready-begin)*1.e3,expected=merit,mode=np.array([m[1]for m in updated])),d

def deployed_weights():
    a=verify(DIR/"dxguard2/weights")
    b=verify(DIR/"dxshift/weights")
    return dict(np.load(a/"paired.npz")),dict(np.load(b/"paired_40401.npz"))
