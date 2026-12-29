"""Measure a 20 Hz software loop with an independent planning thread.
A missed plan is dropped. The inner controller does not wait past the dispatch guard.
"""
from dx_future import *
from dx_fastphase import FixedFeedback,quick_lib,LIVE_FILES_Q
from mx_flow import statcpu
from concurrent.futures import TimeoutError as NoPlan
ISSUE_FILES=FUT_FILES+LIVE_FILES_Q+("dx_issue.py","mx_dxadvance.py",DIR/"dxadvance/summary/done.json")
ISSUE_SET=(("static",0,"plain",0),("local",0,"plain",0),("positive",0,"plain",0),
           ("curve",0,"plain",9),("curve",3,"plain",3),("grid",5,"plain",9),
           ("curve",5,"plain",9),("curve",5,"spatial",9),("curve",7,"plain",9))
ISSUE_NAMES=("static","local","positive","curve_now","curve_3","grid_5","curve_5","shape_5","curve_7")
ISSUE_SEED=4019491
ISSUE_N=72
ISSUE_B=4
ISSUE_COSTS=("elapsed","compute_thread","release_delay","feedback","waiting","environment")
ISSUE_FLAGS=("solver_ms","elapsed_from_due_ms","before_guard","ready","nonzero","entered","cancelled","applied","timely_solution")
ISSUE_GUARD=.002

def issue_sample(seed,i):
    tr=trial(seed,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
    z,j=calibrate(tr)
    sign=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    return tr,z,j,sign

def outcome_worker(m,lag,mode,n,pool):
    tick=time.perf_counter()
    delta,r=advice(m,lag,mode,n,pool)
    finish=time.perf_counter()
    return delta,finish,(finish-tick)*1000.

class Estimation:
    def __init__(self,model,nets):
        self.net=SurfaceFilter("grid_curve",nets["grid_curve"])
        self.observer=model
        self.records=[]
        self.geometry_init()
    def geometry_init(self):
        self.fast=quick_lib()
        self.bodies=[]
        for mass in (0.,1.):
            m=plant.robot(mass)
            self.bodies.append((m,mj.MjData(m),m.body("link6").id))
        self.table=np.empty(CELLS)
        self.changes=0
        self.stamps=np.unique(np.r_[20,np.arange(20,LC,5),LC-1])
        self.table_all=np.empty((len(self.stamps),CELLS))
    def ready(self,k):
        # Geometric expansions depend on the task at t=0, not on future sensing.
        if 1<=k<=len(self.stamps):
            from dx_quickobs import LocalDevice
            LocalDevice.refresh(self,self.observer.ref["qr"][self.stamps[k-1]])
            self.table_all[k-1]=self.table
    def context_table(self):
        index=np.argmin(abs(np.arange(20,LC)[:,None]-self.stamps),axis=1)
        assert self.changes==len(self.stamps)
        return np.ascontiguousarray(self.table_all[index])
    def add(self,k,y):
        self.ready(k)
        a=self.observer;p=a.pi
        rec=a.observer.read(k,y,p.last,p.integral)
        d=make_observation(rec,a.ref,y)
        f=a.net.forward(d)[0]
        packet,z,v,value=surface_features(d,f)
        self.records.append((z,v,value));self.net.add(packet)
    def predict(self,mode,z,j):
        a=self.observer;p=a.pi
        assert p.step==20 and len(self.records)==20
        h,v,f=np.array(self.records).T
        grid_fit=envelope_fit(0.,h,v,f,"observer_pair")
        g=grid_fit
        if mode=="grid":param=g["model"].copy()
        else:param=self.net.surface(np.r_[g["model"],g["spread"],g["mode"]])
        param[0]+=a.ref["nominal"]
        packet=dict(start=20,ref=a.ref,mass=p.mass,preview=p.preview,I=p.integral,last=p.last.copy(),
               next=p.committed.copy(),co=self.context_table(),geometry=a.geom,sensor=a.observer,coef=z,mode=j)
        return estimate_law(packet,param)

def apply_reserved(ctrl,k,current,y,active,edit):
    p=ctrl.pi;ref=ctrl.ref
    u,limited,value=p.act(k,y)
    np.testing.assert_array_equal(u,current)
    if active and k+1<LC:
        assert k>=19
        if k==19:raw=p.committed.copy()
        else:
            point=ctrl.geom.terms(y[:6])[4]
            r=ref["request"][50*k]
            raw=p.preview[k]+ref["axis"][k+1]*p.integral+.60*(ref["map"][:,:2]@(r[:2]-point[:2]))
        p.committed,hit=clip_command(raw+edit[k+1-20],u,ref["q"])
        limited=(limited or hit)if k==19 else hit
    return float(value),limited

def execute_issue(sample,setup,option,worker=None,parallel=None,replay=None,sub=2):
    # replay=None runs with real elapsed time. Replays reuse only packet-miss bits and plan availability.
    tr,z,j,sign=sample
    w,nets=setup;which,lag,mode,scenarios=option
    timed=replay is None
    planned=scenarios>0
    tick=time.perf_counter
    sim=tr["sim"];sim.restore(tr["initial"]);sim.sub=sub
    strategy=which if which in ("static","local")else "dynamic"
    prep=tick()
    ctrl=FixedFeedback({strategy:BASE_GAINS},(None,None,w),strategy,not planned and which!="static",
                       tr["d"]["q"],tr["geo"],tr["tape"],z,j)
    readout=Estimation(ctrl,nets)if planned else None
    history=(tick()-prep)*1000.
    tracking=[];estimates=[];clips=[];steps=[];sent=[];misses=[];edits=[]
    selected=np.zeros((44,6));ongoing=None
    active=False;accepted=False;cancelled=False;applied=False;ready=False
    bias=0.;begin_solver=0.
    t0=tick()
    for k in range(LC):
        due=t0+.05*k if timed else tick()
        if timed:
            remaining=due-tick()
            if remaining>0.:time.sleep(remaining)
        t1=tick();thread=time.thread_time()
        y=sim.x[OBS]+tr["noise"][k]
        if k==0:ctrl.begin(dict(q=tr["d"]["q"],m0=tr["d"]["m0"]),y,sign)
        p=ctrl.pi
        before=p.integral,p.previous_error
        old=p.committed.copy()
        wait=0.
        stop=due+.050
        # A makes no extra probing motion. Consume the real history up to the 950 ms packet only.
        if planned:
            if k<20:readout.add(k,y)
            value,clip=apply_reserved(ctrl,k,old,y,active,selected)
            if k==19:
                begin_solver=due
                current_model=readout.predict(which,z,j)
                if timed:
                    # Only model arrays are visible in this executor, never the plant or future packets.
                    ongoing=worker.submit(outcome_worker,current_model,lag,mode,scenarios,parallel)
                else:calculated=outcome_worker(current_model,lag,mode,scenarios,None)
            if k==19+lag:
                if timed:
                    at=tick();guard=stop-ISSUE_GUARD
                    try:
                        calculated=ongoing.result(timeout=max(0.,guard-at))
                        ready=calculated[1]<=guard and tick()<=guard
                    except NoPlan:ready=False
                    wait=tick()-at
                else:ready=bool(replay[1])
                if ready and not any(misses):
                    accepted=True;selected=calculated[0];active=bool(abs(selected).max()>1.e-10)
                    # Add the first available edit to the original delayed command, never earlier.
                    if active:
                        if k==19:raw=p.committed.copy()
                        else:
                            point=ctrl.geom.terms(y[:6])[4];r=ctrl.ref["request"][50*k]
                            raw=p.preview[k]+ctrl.ref["axis"][k+1]*p.integral+.60*(ctrl.ref["map"][:,:2]@(r[:2]-point[:2]))
                        p.committed,hit=clip_command(raw+selected[lag],old,ctrl.ref["q"])
                        clip=(clip or hit)if k==19 else hit
        elif which=="positive":
            rec=ctrl.observer.read(k,y,p.last,p.integral)
            d=make_observation(rec,ctrl.ref,y)
            instant=ctrl.net.forward(d)[0][0];local=float(d["aux"][23])
            bias=.8*bias+.2*(float(instant)-local)
            value=local+max(0.,bias)
            clip=ctrl.advance(k,value,rec["p"],float(d["aux"][24]))
        else:
            value,point,q=ctrl.read(k,y);clip=ctrl.advance(k,value,point,q)
        if not np.array_equal(old,p.last):raise ArithmeticError("committed command")
        cpu=time.thread_time()-thread
        end=tick()
        miss=(end>stop)if timed else bool(replay[0][k])
        if miss:
            p.committed=old.copy();p.integral,p.previous_error=before
            cancelled=cancelled or active
            active=False
        change=active and 19<=k<LC-1 and abs(selected[k-19]).max()>1.e-10
        applied=applied or change
        a=tick()
        tracking.append(sim.step(old,tr["real"][50*k:50*(k+1)]))
        steps.append(np.array([end-due,cpu,t1-due,end-t1-wait,wait,tick()-a])*1000.)
        clips.append(clip and not miss);sent.append(old);edits.append(bool(change))
        estimates.append(value);misses.append(miss)
    diag=np.zeros(len(ISSUE_FLAGS))
    if planned:
        if timed:calculated=ongoing.result()
        computed,finish,wall=calculated
        done=finish-begin_solver
        diag[:]=[wall,done*1000.,done<=(lag+1)*.05-ISSUE_GUARD,ready,abs(computed).max()>1.e-10,
                accepted,cancelled,applied,done<=(lag+1)*.05]
        assert not any(edits[:19+lag])
        if not accepted:assert not applied
    np.testing.assert_allclose(ctrl.ref["request"],tr["ref"]["request"],rtol=0.,atol=1.e-9)
    cmd=np.stack(sent);late=np.array(misses)
    np.testing.assert_array_equal(cmd[1:][late[:-1]],cmd[:-1][late[:-1]])
    assert abs(np.diff(cmd,axis=0)).max()<=.02500001 and abs(cmd-tr["ref"]["q"]).max()<=.12000001
    traces=(np.vstack(tracking),np.asarray(estimates),np.r_[False,clips[:-1]],np.r_[False,edits[:-1]],cmd)
    result0=evaluate_contact(ctrl.ref,traces)
    return dict(y=result0,ms=np.stack(steps),mask=late,cmd=cmd,solution=diag,prep_ms=float(history))
