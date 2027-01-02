"""Wall-clock simulation. The planner process never gets a plant, hidden identity, true future or prebuilt command."""
import os,time,traceback
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from mx_yadirect import bound
from tq_control import (init,estimator,identify,geometry,optimize,recovery,np,material,noise,system,
                       Causal,task_axis)
from tn_kin import prepare,Geometry,backend
from tl_plant import plant,law,step_command
from tm_program import score
from mx_flow import DIR,verify
from mx_tnplan import tag,SPEC
from tn_arm import replay
from mx_tqplan import ALL
STAMP=time.perf_counter
START=(18,32)
def calculate(d,co,base,rule,first,nets,pool):
    est=None if rule=="classic"else estimator(d,nets["coupled"if rule=="neural"else"direct"])
    def one(mode):
        p,v=identify(d,co,mode,est,4,0. if est is None else .38)
        return p,geometry(d,p,co,24 if first else 38)
    items=list(pool.map(one,(0,2)))if pool else list(map(one,(0,2)))
    values,scenes=map(list,zip(*items))
    if first:return optimize(d,co,scenes)
    anchors={id(p):w for p,w in items}
    solve=bound(recovery,geometry=lambda obj,p,geo,first:anchors[id(p)])
    return solve(d,base,co,values)
def worker(pipe):
    try:
        nets=init();backend()
        pool=ThreadPoolExecutor(max_workers=2)
        pipe.send("ready")
        while True:
            data=pipe.recv()
            if data is None:break
            if data[0]=="configure":
                _,initial,ref,goal,span=data
                t=STAMP();geo=Geometry(initial);co=prepare(initial,ref,knots=4)
                pipe.send(("configured",STAMP()-t));continue
            slot,rule,use_pair,H,base,delta,mass=data
            t=STAMP()
            d=SimpleNamespace(q=initial,geo=geo,obs=H["obs"],cmd=base+delta,x=H["x"],pri=H["pri"],
                   geometry=H["physics"],span=span,cut=START[slot],mass=mass,ref=ref,goal=goal)
            assert len(d.obs)==d.cut+1 and not delta[:24].any()
            update,meta=calculate(d,co,base,rule,slot==0,nets,pool if use_pair else None)
            finish=STAMP()
            pipe.send((slot,update,meta,finish-t,finish))
        pool.shutdown()
    except BaseException:pipe.send(("error",traceback.format_exc()))
    finally:pipe.close()
def receive(pipe):
    v=pipe.recv()
    if isinstance(v,tuple)and v[0]=="error":raise RuntimeError(v[1])
    return v
def launch():
    ctx=mp.get_context("spawn")
    a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,))
    p.start();b.close()
    assert receive(a)=="ready"
    return a,p
def close(pipe,p):
    if p.is_alive():pipe.send(None)
    p.join();pipe.close()
    assert p.exitcode==0
def pause(end):
    remain=end-STAMP()
    if remain>0:time.sleep(remain)
def expected(r,i,h,rep,den,rule,mask):
    path=verify(DIR/"tqplan"/tag(r,i))
    j=SPEC.index((h,rep,den))
    name=({(False,False):"hold",(True,False):rule+"_once",(True,True):rule+"_twice",(False,True):rule+"_late"})[mask]
    with np.load(path/"choice.npz")as f:
        u=f["cmd"][j]+f["delta"][j,ALL.index(name)]
    return name,u
def episode(pipe,r,i,h,rep,den,rule,use_pair,timed=True,group="dev",inspect=True):
    tr,profile,gain=material(r,i,"brake",h,group)
    arm=system(tr,profile,r,i,den);meter=noise(r,i,48,rep,after=15)
    kp=arm.args[0][30:36].copy()
    agent=law(tr,"lead",sensor=False);sensor=Causal(tr.q0,"brake",task_axis(tr))
    prep_start=STAMP()
    pipe.send(("configure",tr.q0,tr.ref[::50].copy(),tr.target[:,:3].copy(),int(tr.case)))
    mode,build=receive(pipe);assert mode=="configured"
    setup=STAMP()-prep_start
    # Known command after payload history: construct the unmodified program once the estimate is available.
    raw=np.tile(tr.q0,(48,1));change=np.zeros_like(raw)
    observed=[];features=[];pri=[];matrix=[];issued=[];traces=[]
    accept=[False,False];data=[None,None];previous=[None,None]
    begin=np.zeros(2);end=np.zeros(2);recv=np.zeros(2);compute=np.zeros(2)
    pickup=np.zeros(2);preview=np.zeros(2);moves=np.zeros(2);times=[]
    t0=STAMP()
    def collect():
        index,update,stats,dt,finish=receive(pipe)
        recv[index]=STAMP()-t0
        assert data[index]is None
        data[index]=update;end[index]=finish-t0;compute[index]=dt
        assert not update[:(24 if index==0 else 38)].any()
        moves[index]=abs(update).max()
    for k in range(48):
        due=t0+k*.05
        if timed:pause(due)
        wake=STAMP()
        if k==2:arm.args[0][30:36]=kp*gain
        y=np.r_[arm.x[12:18],arm.x[24:30]]+meter[k]
        u=(raw[k]+change[k]).copy();issued.append(u);sent=STAMP()
        x,b,g=sensor.measure(k,y,u,tr.target[k*50])
        observed.append(y);features.append(x);pri.append(b);matrix.append(g)
        if k<10:
            raw[k+1],_=step_command(agent,k,y,raw[k],sensor.axis,0.,(.12,.025))
            if k==9:
                for q in range(10,47):
                    raw[q+1],_=step_command(agent,q,np.zeros(12),raw[q],sensor.axis,0.,(.12,.025))
        if k in START:
            slot=START.index(k)
            H=dict(obs=np.stack(observed),x=np.stack(features),pri=np.stack(pri),physics=np.stack(matrix))
            begin[slot]=STAMP()-t0
            pipe.send((slot,rule,use_pair,H,raw.copy(),change.copy(),agent.estimate))
        traces.append(arm.step(u,tr.e[k*50:(k+1)*50]))
        work=STAMP()
        if k in (23,37):
            slot=0 if k==23 else 1
            deadline=t0+START[slot]*.05+.275
            previous[slot]=change.copy()
            while data[slot]is None:
                if timed and not pipe.poll(max(0.,deadline-STAMP())):break
                collect()
            if data[slot]is not None and (not timed or recv[slot]<=deadline-t0):
                candidate=change+data[slot]
                assert abs(candidate).max()<=.001500001
                assert abs(raw+candidate-tr.q0).max()<=.12000001 and abs(np.diff(raw+candidate,axis=0)).max()<=.02500001
                ready=STAMP()
                if not timed or ready<=deadline:
                    change=candidate;accept[slot]=True
            pickup[slot]=STAMP()-t0
        done=STAMP()
        times.append([(wake-due),(sent-due),(work-wake),(done-due),float(timed and done>due+.05)])
    if timed:pause(t0+2.4)
    while any(x is None for x in data):collect()
    u=np.stack(issued)
    np.testing.assert_array_equal(u,raw+change)
    check=0.;scoregap=0.;name="warm"
    perf=score(tr,np.concatenate(traces),np.zeros(48))[:-1]
    if inspect:
        name,ref=expected(r,i,h,rep,den,rule,tuple(accept))
        check=abs(u-ref).max()
        assert check<1.e-9,(r,i,h,rule,name,check)
        p=verify(DIR/"tqexec"/tag(r,i))
        with np.load(p/"actual.npz")as f:
            scoregap=abs(perf-f["y"][SPEC.index((h,rep,den)),ALL.index(name)]).max()
        assert scoregap<1.e-6,scoregap
    plant.robot.cache_clear()
    shifts=np.array(START)*.05
    return dict(timing=np.array(times),score=perf,cmd=u,accepted=np.array(accept),used=np.array(accept)&(moves>1.e-12),
        ready=(recv-shifts)*1000.,finish=(end-shifts)*1000.,compute=compute*1000.,sent=(begin-shifts)*1000.,
        pickup=(pickup-shifts)*1000.,moves=moves,setup=setup*1000.,gap=check,scoregap=scoregap),name
