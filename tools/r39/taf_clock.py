"""TAF software clock. The planner process has no seed, hidden gain, device or pre-generated solution."""
from ts_clock import (mp,traceback,Geometry,prepare,SimpleNamespace,receive,close,STAMP,pause,law,Causal,noise,
       material,system,task_axis,step_command,plant,score,DIR,verify,SPEC,tag)
from taf_parallel import (first,late,np,ThreadPoolExecutor,driver,network,CUT,FIRST,OBSERVE,UPDATE)
from tae_control import restricted_baseline,impulses
from tq_control import recovery
from tn_arm import replay
from tn_kin import backend
from mx_yadirect import bound
from functools import lru_cache
START=(CUT,OBSERVE)
METHODS=("serial","standard","tracking","active")
def worker(pipe):
    pool=ThreadPoolExecutor(max_workers=9)
    try:
        nets=network();driver();backend()
        pipe.send("ready")
        while True:
            v=pipe.recv()
            if v is None:break
            if v[0]=="configure":
                _,q,ref,goal,span=v
                t=STAMP();geo=Geometry(q);co=prepare(q,ref,knots=4);bank=None
                pipe.send(("configured",STAMP()-t));continue
            index,method,H,raw,change,mass=v
            t=STAMP()
            d=SimpleNamespace(q=q,ref=ref,goal=goal,span=span,cmd=raw+change,geo=geo,mass=mass,
                   cut=START[index],**H)
            assert len(d.obs)==d.cut+1 and not change[:FIRST].any()
            if not index:
                if method=="serial":
                    bank,worlds=restricted_baseline(d,co,nets,"partial")
                    c=STAMP()
                    u,_,_,idx,_=impulses(d,co,bank,worlds)
                    k=int(idx[1]);move=u[k];times=np.array([c-t,STAMP()-c,0.])
                else:move,bank,k,times=first(d,co,nets,pool,method)
            else:
                # Use the actual command received. If the first optimization missed, this is a no-action history.
                assert bank is not None
                move=late(d,co,bank,raw,pool);k=-1;times=np.zeros(3)
            finished=STAMP()
            pipe.send((index,move,k,times,finished-t,finished))
    except BaseException:pipe.send(("error",traceback.format_exc()))
    finally:pool.shutdown();pipe.close()
def launch():
    ctx=mp.get_context("spawn")
    a,b=ctx.Pipe()
    child=ctx.Process(target=worker,args=(b,))
    child.start();b.close();assert receive(a)=="ready";return a,child
@lru_cache(None)
def audit_nets():return network()
def replay_signed(r,i,h,rep,den,method,mask,motion,chosen,u,perf):
    j=SPEC.index((h,rep,den))
    with np.load(verify(DIR/"taeplan"/tag(r,i))/"action.npz")as f:
        expected=1 if method=="standard"else int(f["choice"][j,0 if method=="tracking"else 1])
        raw=f["base"][j];target=f["wire"][j];prefix=f["prefix"][j,0,:11]
    with np.load(verify(DIR/"taeexec"/tag(r,i))/"record.npz")as f:
        costs=f["y"][j]
    assert chosen==expected,(chosen,expected)
    if mask[1]:
        slot=expected if mask[0]else 0
        ref=raw+target[slot*2+1];truth=costs[slot*2+2]
        event="accepted"if mask[0]else "late_only"
    elif not mask[0]:
        ref=raw;truth=costs[0];event="hold"
    else:
        # This outcome did not occur in the offline two-plan bank. Rebuild just its first action after the clock stops.
        from tn_arm import context
        d,co=context(r,i,h,den,rep=rep,cut=CUT)
        b,v=restricted_baseline(d,co,audit_nets(),"partial")
        pred=impulses(d,co,b,v)[0][expected]
        ref=raw+pred;event="first_only"
        truth=replay(r,i,h,den,dict(cmd=raw,prefix=prefix,delta=np.stack([raw*0.,pred])),rep=rep)[0][1]
    a=float(abs(ref-u).max());g=float(abs(truth-perf).max())
    base_gap=float(abs(motion[0][:UPDATE]-target[expected*2+1,:UPDATE]).max())
    assert max(a,base_gap)<1.e-9 and g<1.e-6,(a,g,base_gap)
    return event,max(a,base_gap),g,costs[0],costs[2*expected+2]
def episode(pipe,r,i,h,rep,den,method,timed=True,group="dev",inspect=True):
    tr,pr,gain=material(r,i,"brake",h,group)
    arm=system(tr,pr,r,i,den);meter=noise(r,i,48,rep,after=15)
    kp=arm.args[0][30:36].copy()
    agent=law(tr,"lead",sensor=False);sensor=Causal(tr.q0,"brake",task_axis(tr))
    prep=STAMP()
    pipe.send(("configure",tr.q0,tr.ref[::50].copy(),tr.target[:,:3].copy(),int(tr.case)))
    tag0,_=receive(pipe);assert tag0=="configured"
    setup=STAMP()-prep
    raw=np.tile(tr.q0,(48,1));change=np.zeros_like(raw)
    history={k:[]for k in ("x","pri","geometry","obs")}
    issued=[];traces=[];timing=[]
    accepted=np.zeros(2,dtype=bool);motion=[None,None];picked=[-1,-1]
    cost=np.zeros(2);finish=np.zeros(2);got=np.zeros(2);commit=np.zeros(2)
    compute=np.zeros((2,3));start=STAMP()
    def collect():
        idx,act,which,stages,elapsed,end=receive(pipe)
        got[idx]=STAMP()-start
        assert motion[idx]is None and not act[:(FIRST if not idx else UPDATE)].any()
        motion[idx]=act;picked[idx]=which
        finish[idx]=end-start;cost[idx]=elapsed;compute[idx]=stages
    for k in range(48):
        expected=start+k*.05
        if timed:pause(expected)
        ready=STAMP()
        if k==2:arm.args[0][30:36]=kp*gain
        y=np.r_[arm.x[12:18],arm.x[24:30]]+meter[k]
        sent=raw[k]+change[k];issued.append(sent);at=STAMP()
        a,b,c=sensor.measure(k,y,sent,tr.target[k*50])
        for key,z in zip(history,(a,b,c,y)):history[key].append(z)
        if k<10:
            raw[k+1],_=step_command(agent,k,y,raw[k],sensor.axis,0.,(.12,.025))
            if k==9:
                for j in range(10,47):raw[j+1],_=step_command(agent,j,np.zeros(12),raw[j],sensor.axis,0.,(.12,.025))
        if k in START:
            idx=START.index(k)
            packet={q:np.stack(v)for q,v in history.items()}
            pipe.send((idx,method,packet,raw.copy(),change.copy(),agent.estimate))
        traces.append(arm.step(sent,tr.e[50*k:50*k+50]));advanced=STAMP()
        if k in (FIRST-1,UPDATE-1):
            idx=int(k==UPDATE-1);deadline=start+START[idx]*.05+.275
            while motion[idx] is None:
                if timed and not pipe.poll(max(0.,deadline-STAMP())):break
                collect()
            if motion[idx] is not None and (not timed or got[idx]<=deadline-start):
                z=change+motion[idx]
                assert abs(z).max()<=.001500001 and abs(raw+z-tr.q0).max()<.120000001
                assert abs(np.diff(raw+z,axis=0)).max()<.025000001
                if not timed or STAMP()<=deadline:change=z;accepted[idx]=True
            commit[idx]=STAMP()-start
        stop=STAMP()
        timing.append([ready-expected,at-expected,advanced-ready,stop-expected,float(timed and stop>expected+.05)])
    if timed:pause(start+2.4)
    while any(x is None for x in motion):collect()
    u=np.stack(issued);np.testing.assert_array_equal(u,raw+change)
    perf=score(tr,np.concatenate(traces),np.zeros(48))[:-1]
    event="pilot";ref=perf;ideal=perf;gap=0.;metric=0.
    if inspect:
        event,gap,metric,ref,ideal=replay_signed(r,i,h,rep,den,method,accepted,motion,picked[0],u,perf)
    plant.robot.cache_clear()
    offsets=np.array(START)*.05
    return dict(score=perf,baseline=ref,ideal=ideal,wire=u,chosen=np.asarray(picked[0]),timing=np.stack(timing),
          accepted=accepted,used=accepted&np.array([abs(q).max()>1.e-12 for q in motion]),
          setup=np.asarray(setup*1000.),cost=cost*1000.,finish=1000.*(finish-offsets),got=(got-offsets)*1000.,
          committed=(commit-offsets)*1000.,parts=compute[0]*1000.,gap=np.asarray(gap),score_gap=np.asarray(metric)),event
