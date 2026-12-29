"""A single externally paced 20 Hz stream with pre-committed references. Simulation only.
Hold the actual current command when the next one failed its deadline; do not reuse stale requests.
"""
from mx_dxjointpulse import *
from dx_cache import *
from mx_flow import statcpu

RT_FILES=ABCFILES+CACHE_FILES+("mx_dxjointpulse.py","mx_dxcache.py","dx_streamclock.py",
        DIR/"dxcache/weights/done.json",DIR/"dxduocontrol/summary/done.json",DIR/"dxjointpulse/summary/done.json")
LIVE_SET=("static","physical","plain","gate_features","attention_feedback","attention_action","abc")
RT_MODES=("steady","servo","meter","torque","rough","mixture","movement","varying")
RT_SEED=4018881
RT_N=96

def stream_models():
    return (load_cpu(verify(DIR/"dxduocpu/weights")),cache_models(verify(DIR/"dxcache/weights")),read_critics())

def fresh_case(i,seed=RT_SEED):
    tr,z,j=start_parent(seed,i)
    kind=RT_MODES[(i//12)%len(RT_MODES)]
    c=perturbation(tr,seed,i,kind,"test")
    requested=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    return tr,z,j,c,requested

class AgentStream:
    def __init__(self,config,geom,initial_q,tape,z,j,networks,sign):
        self.g=geom;self.z=z;self.j=j;self.sign=sign
        self.origin=initial_q.copy()
        self.sent=tape[-1].copy();self.tape=tape
        self.config=config
        self.upper=None
        # Only free-space history is available. No contact-start q, current or future observation.
        stamp=dict(q=self.origin,last=self.sent.copy(),start=self.sent.copy())
        a=dict(geo=geom,ref=stamp,tape=self.tape)
        if config!="static":self.upper=SplitObserver(a,z,j)
        base,attn,heads=networks
        if config=="abc":
            ctl=ABC.__new__(ABC)
            ctl.policy="directed";ctl.kind="gate_features";ctl.variant="paired";ctl.guarded=False
            ctl.observer=self.upper;ctl.core=Predictor("gate_features",base)
            ctl.critic=ContrastCPU("paired",heads["gate_features","paired"])
            ctl.pack=None;ctl.replacement=None
        else:
            ctl=ControlD.__new__(ControlD)
            ctl.kind="gate_features"if config.startswith("attention")else config
            ctl.mode="static"if config=="static"else "action"if config=="attention_action"else "feedback"
            ctl.model=self.upper
            ctl.core=CachedReadout(ctl.kind,attn[ctl.kind])if config.startswith("attention")else Predictor(ctl.kind,base)
            ctl.offsets=None;ctl.recent=0.;ctl.displaced=0.
        self.program=ctl

    def reference(self,y):
        ref=context(dict(q=self.origin,m0=self.initial_mass),self.g,self.sent,y,self.sign,2.)
        self.ref=ref
        if self.upper is not None:
            self.upper.ref=ref
            self.upper.filter.last=ref["start"].copy()
        self.low=Delayed(dict(geo=self.g,ref=ref),self.z,self.j,"static",None,BASE_GAINS)
        if self.config=="abc":self.program.alpha=self.low
        else:self.program.alt=self.low

    def choose(self,k,y):
        self.rollback=(self.low.integral,self.low.previous_error)
        a=self.program.apply(k,y)if self.config=="abc"else self.program.update(k,y)
        if not np.array_equal(a[0],self.sent):raise RuntimeError("late change to committed command")
        return a

    def accept(self,k,late):
        if late:
            self.low.committed=self.sent.copy()
            self.low.integral,self.low.previous_error=self.rollback
            if self.config!="abc":self.program.saved_integral=self.low.integral
        self.sent=self.low.committed.copy()

def paced_d(data,config,nets,control="offline",mask=None,sub=2):
    tr,z,j,c,sign=data
    env=World(tr,c,sub)
    tick=time.perf_counter
    t=tick()
    driver=AgentStream(config,tr["geo"],tr["d"]["q"],tr["tape"],z,j,nets,sign)
    driver.initial_mass=tr["d"]["m0"]
    setup=(tick()-t)*1.e3
    stamps=[];history=[];wire=[];rejected=[];est=[];clips=[];choices=[];pending=[]
    first=0.
    start=tick()
    try:
        for k in range(LC):
            due=start+.05*k if control=="timed"else tick()
            slack=due-tick()
            if control=="timed"and slack>0.:time.sleep(slack)
            before=tick()
            # Actuator has the current command in hand. Observe at this instant and
            # compute a candidate for the next interval on the same wall-clock time line.
            active=driver.sent.copy()
            y=env.sensed(k)
            if not k:
                s=tick();driver.reference(y);first=1.e3*(tick()-s)
            u,flag,force,a=driver.choose(k,y)
            end=tick()
            ms=(end-due)*1000.
            late=bool(mask[k])if control=="replay"else bool(ms>50.)if control=="timed"else False
            requested=driver.low.committed.copy()
            driver.accept(k,late)
            if late and not np.array_equal(active,driver.sent):raise RuntimeError("fallback")
            if not np.array_equal(active,u):raise RuntimeError("active")
            if k<LC-1:pending.append(requested)
            b=tick()
            history.append(env.advance(k,u))
            stamps.append([(before-due)*1.e3,(end-before)*1.e3,ms,(tick()-b)*1.e3])
            wire.append(u);est.append(force);rejected.append(late)
            choices.append(0 if late else a);clips.append(False if late else flag)
    finally:env.reset_parameters()
    u=np.stack(wire);bad=np.array(rejected)
    np.testing.assert_array_equal(u[1:],np.where(bad[:-1,None],u[:-1],np.stack(pending)))
    assert abs(np.diff(u,axis=0)).max()<.02500001
    rec=(np.vstack(history),np.array(est),np.r_[False,clips[:-1]],np.array(choices),u)
    val=evaluate_contact(driver.ref,rec)
    return dict(y=val,times=np.array(stamps),late=bad,commands=u,proposal=np.stack(pending),
              warm=setup,reference=first)
