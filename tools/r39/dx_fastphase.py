"""Randomized, paired exact-vs-local controller runs. Same high-level model and same tuned gains.
Use only the state head for feedback. Keep original task physics and evaluate actual deadline holds.
"""
from dx_quickobs import *
from mx_dxphasecal import *
from mx_flow import statcpu
LIVE_FILES_Q=QO_FILES+PC_FILES+("mx_dxphasecal.py","mx_dxquickcheck.py","dx_fastphase.py",
       DIR/"dxquickcheck/summary/done.json",DIR/"dxphasecal/summary/done.json")
PAIR_KEYS=("local","dynamic","mixed")
LIVE_Q=(("static",False),)+tuple((k,f)for k in PAIR_KEYS for f in (False,True))
LABEL_Q=tuple(k+("_local_step"if fast else "_full_step")for k,fast in LIVE_Q)
ENV_Q=("steady","servo","torque","meter","mixture","varying")
HQ=4019270
NQ=72

def late_config():
    cfg=json.loads((verify(DIR/"dxphasecal/summary")/"result.json").read_text())["settings"]
    return {k:tuple(cfg[k]["gains"])for k in (*PAIR_KEYS,"static")},read_models(verify(DIR/"dxphasecal/weights"))
def paired_initial(i,seed=HQ):
    tr,z,j=phase_trial(seed,i,False)
    c=phase_condition(tr,seed,i,ENV_Q[i//12%len(ENV_Q)])
    sign=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    return tr,z,j,c,sign

class FixedFeedback(PhaseLaw):
    def __init__(self,settings,nets,name,fast,q,geo,prior,z,j):
        self.key=name
        self.geom=geo
        self.params=settings[name]
        self.moving_bias=0.;self.adjust=0.
        self.fast=fast;self.z=z;self.j=j
        self.observer=None;self.net=None
        self.initial=prior[-1].copy()
        if name!="static":
            view=dict(geo=geo,ref=dict(q=q,start=prior[-1],last=prior[-1]),tape=prior)
            self.observer=(LocalObserver if fast else SplitObserver)(view,z,j)
            if name=="local":self.net=Predictor(name,{})
            else:self.net=CachedReadout("gate_features",nets[2])
    def begin(self,d,y,sign):
        ref=(native_context if self.fast else context)(d,self.geom,self.initial,y,sign)
        if self.observer is not None:
            self.observer.ref=ref;self.observer.filter.last=ref["start"].copy()
        self.ref=ref
        self.pi=Delayed(dict(geo=self.geom,ref=ref),self.z,self.j,"static",None,self.params)
        self.offset=gravity_tape(self.pi,self.z)if self.key!="static"else None

def actual_clock(sample,setup,method,pace=False,mask=None,sub=2):
    which,fast=method
    tr,z,j,c,sign=sample
    env=World(tr,c,sub)
    tick=time.perf_counter
    clock_cpu=time.thread_time
    t=tick()
    a=FixedFeedback(*setup,which,fast,tr["d"]["q"],tr["geo"],tr["tape"],z,j)
    prep=1000.*(tick()-t)
    current=a.initial.copy()
    data=[];est=[];main=[];wire=[];flags=[];delays=[];proposed=[]
    c0=statcpu()
    start=tick()
    try:
        for k in range(LC):
            due=start+.05*k if pace else tick()
            if pace:
                delay=due-tick()
                if delay>0.:time.sleep(delay)
            now=tick();cpu=clock_cpu()
            y=env.sensed(k)
            if k==0:a.begin(dict(q=tr["d"]["q"],m0=tr["d"]["m0"]),y,sign)
            p=a.pi
            old=(p.integral,p.previous_error)
            value,point,factor=a.read(k,y)
            clip=a.advance(k,value,point,factor)
            if not np.array_equal(current,p.last):raise RuntimeError("uncommitted current action")
            request=p.committed.copy()
            time_cpu=clock_cpu()-cpu
            stop=tick();elapsed=stop-due
            late=bool(mask[k])if mask is not None else (elapsed>.050 if pace else False)
            if late:
                p.committed=current.copy()
                p.integral,p.previous_error=old
            op=tick();data.append(env.advance(k,current))
            main.append(np.r_[1.e3*(now-due),1.e3*(stop-now),1.e3*time_cpu,1.e3*elapsed,1.e3*(tick()-op)])
            wire.append(current);proposed.append(request)
            flags.append(clip and not late);delays.append(late);est.append(value)
            current=p.committed.copy()
    finally:env.reset_parameters()
    c1=statcpu()
    cmd=np.stack(wire);plan=np.stack(proposed)
    bad=np.asarray(delays)
    np.testing.assert_array_equal(cmd[1:],np.where(bad[:-1,None],cmd[:-1],plan[:-1]))
    assert abs(np.diff(cmd,axis=0)).max()<.02500001
    history=(np.vstack(data),np.asarray(est),np.r_[False,flags[:-1]],np.zeros(LC),cmd)
    return dict(y=evaluate_contact(a.ref,history),ms=np.stack(main),hold=bad,cmd=cmd,desired=plan,
          group_cpu=(c1[0]-c0[0])*1.e-6/(c1[1]-c0[1]),setup_ms=prep)
