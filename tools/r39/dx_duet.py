"""Paired mechanical changes under committed feedback, plus three physically executed interventions.
Synthetic hidden labels are written separately. The online packet interface never receives the event table.
"""
from dx_split import *

DUO_FILES=SPLIT_FILES+("dx_duet.py",)
POLICY_TRAIN=((0.,.28,.20,0.),(.60,.46,.60,.22),(1.2,.46,.60,0.),
              (.6,.28,.20,0.),(1.2,.28,.20,0.),(.0,.18,.60,.22))
POLICY_TEST=((.90,.36,.34,.09),(1.20,.46,.20,0.))
CASES_D=("steady","servo","torque","meter","movement","missing","mixture","rough","varying")
FIT_D=("servo","torque","meter","movement","missing","mixture","rough")
BIAS_D=np.array((0.,-.35,.35))
LEN_D=LC-1
REPLY=16
DAREA=("mean_N","tracking_N","peak_N","xy_mm",
       *[f"I{k+1}"for k in range(6)],*[f"T{k+1}"for k in range(6)])

def sample_setup(seed,i,split):
    train=split in ("train","tune")
    gen=np.random.default_rng([seed,i,871])
    program=C_DRIVER[i%(2 if train else 4)]
    choices=POLICY_TRAIN if train else POLICY_TEST
    settings=choices[int(gen.integers(len(choices)))]
    strength=float(gen.uniform(1.4,2.6))if train else 2.
    surf=C_MATERIALS[int(gen.integers(2))]if train else "spatial"if (i//4)%2 else "linear"
    if train:
        # Anchor and changed branch share the same draw; do not encode the draw in the model inputs.
        cases=("steady",FIT_D[int(gen.integers(len(FIT_D)))])
    else:cases=CASES_D
    return dict(program=program,strength=strength,surface=surf,settings=settings,cases=cases)

def perturbation(tr,seed,i,kind,split):
    # A latent episode can be a step, ramp or varying response. Kt affects the real plant,
    # the telemetry scaling is applied only to arrived readings. Neither is passed to the learner.
    gen=np.random.default_rng([seed,i,882])
    test=split not in ("train","tune")
    start=int(gen.integers(10,41))
    duration=int(gen.choice((3,6,9)if test else (0,0,1,4)))
    k=np.arange(LC)
    arc=np.clip((k-start+1.)/max(duration,1),0.,1.)
    if kind=="varying":
        arc*=np.cos((k-start)*.21)
    shock=gen.choice([-1.,1.])
    amplitude=gen.uniform(.14,.38)if not test else gen.uniform(.24,.42)
    g=np.ones((LC,6));meter=np.ones_like(g);kt=np.ones_like(g)
    env=tr["real"].copy();noise=tr["noise"].copy()
    if kind in ("servo","mixture","varying"):
        scale=1.+(gen.uniform(-.19,.19,6)if test else 0.)
        g+=(arc[:,None]*amplitude*shock)*scale
        if kind=="mixture":g=1.+(g-1.)*.70
        if test:
            # The expanded kernel handles per-axis proportions externally.
            assert np.ptp(g,axis=1).max()>0.
    def changes():
        mag=gen.uniform(.025,.075)if not test else gen.uniform(.045,.095)
        if test:
            sign=float(gen.choice([-1.,1.]))
            r=gen.choice([1.,-1.],size=6) if gen.random()<.5 else np.full(6,sign)
        else:r=gen.uniform(-1.,1.,6)
        return arc[:,None]*r*mag
    if kind in ("torque","varying"):kt+=changes()
    if kind in ("meter","mixture"):meter+=changes()
    if kind in ("movement","mixture"):
        offset=gen.choice([-1.,1.])*gen.uniform(.00045,.00160)
        if kind=="mixture":offset*=.7
        env[:MSEC,2]+=np.repeat(offset*arc,50)
        env[-1,2]=env[-2,2]
    if kind=="missing":env[:,2]=-2.
    if kind=="rough":noise[1:]*=gen.uniform(2.,3.)if not test else 3.5
    assert g.min()>.45 and g.max()<1.55 and kt.min()>.8 and meter.min()>.8
    return dict(kp=g,kt=kt,meter=meter,env=env,noise=noise,start=start,duration=duration)

class World:
    """Environment-only execution. The interface to the controller is read, then advance."""
    def __init__(self,tr,changes,sub=2):
        self.o=tr["sim"];self.o.restore(tr["initial"]);self.o.sub=sub
        self.g=tr["geo"];self.c=changes
        self.nom=self.o.args[0].copy()
        self.o.args[0][:]=self.nom
        self.prior=0.
    def reset_parameters(self):self.o.args[0][:]=self.nom
    def begin(self,k):
        o,c=self.o,self.c
        o.args[0][24:30]=self.nom[24:30]*c["kt"][k]
        o.args[0][30:36]=self.nom[30:36]*c["kp"][k]
    def sensed(self,k):
        y=self.o.x[OBS].copy()
        y[6:]*=self.c["meter"][k]
        return y+self.c["noise"][k]
    def advance(self,k,u):
        self.begin(k)
        return self.o.step(u,self.c["env"][k*50:(k+1)*50])
    def truth(self,k):
        # Kp and Kt act over the JUST FINISHED interval. An unseen change cannot have a prior effect.
        o=self.o;c=self.c;a=max(0,k-1)
        f=force_label(self.g,o.x,c["env"][k*50])
        tau=plant.K*(o.x[:6]-o.x[12:18])+self.nom[12:18]*(o.x[6:12]-o.x[18:24])
        p=(c["kp"][a].mean()-1.)/.22
        ratio=(c["kt"][a]/c["meter"][k]-1.)/.05
        return np.r_[f,self.prior,o.x[18:24],tau],np.r_[p,ratio],o.x[24:30].copy()

def segment(v,req):
    x=v[:,50]
    err=x-req[:,3]
    xy=v[:,44:46]-req[:,:2]
    return np.r_[x.mean(),rms(err),v[:,57].max(),1.e3*np.sqrt(np.mean((xy*xy).sum(1))),
                  v[:,59:65].max(0),v[:,65:71].max(0)]

def proposals(ref,k,u,next_cmd):
    return np.stack([clip_command(next_cmd+ref["axis"][k+1]*bias,u,ref["q"])[0]for bias in BIAS_D])

def paired_after(world,ref,k,u,options,forks):
    current=world.advance(k,u)
    world.prior=float(current[:,50].mean())
    result0=[segment(current,ref["request"][k*50:(k+1)*50])]
    if forks:
        s=world.o.state()
        try:
            for q in options:
                world.o.restore(s)
                result0.append(segment(world.advance(k+1,q),ref["request"][(k+1)*50:(k+2)*50]))
        finally:
            world.o.restore(s);world.begin(k)
    return np.stack(result0)

def predict_branches(est,v,ref,k,issued,options):
    # One-step contact law anchored at the current estimated force; no actual terrain lookup.
    m=est.filter.obs.device;s=m.state()
    n=v["mechanics"][0]
    j=est.filter.geo.terms(m.x[12:18])[3]
    speed=j[2]@m.x[18:24]
    plane=v["p"][2]+max(0.,n+8.*speed)/900. if n>.075 else ref["nominal"]
    e=env_for(1,50,plane,900.,8.)
    predicted=[]
    try:
        z=m.step(issued,e)
        predicted.append(segment(z,ref["request"][k*50:(k+1)*50]))
        middle=m.state()
        for q in options:
            m.restore(middle)
            z=m.step(q,e)
            predicted.append(segment(z,ref["request"][(k+1)*50:(k+2)*50]))
    finally:m.restore(s)
    return np.stack(predicted)

def action_input(ref,y,last,k,u,choices):
    a=ref["request"][k*50:(k+2)*50,3]
    return np.r_[(u-last)/.025,(u-y[:6])/.08,(choices[0]-u)/.025,
           (choices[1]-choices[0])/.002,(choices[2]-choices[0])/.002,
           a[0]/2.,a[:50].mean()/2.,a[50:].mean()/2.,a[-1]/2.].clip(-10.,10.)

def causal_packet(model,alt,k,y):
    ref=alt.ref
    last=alt.last
    declared=alt.committed.copy()
    record=model.read(k,y,last,alt.integral)
    issued,lim,_=alt.act(k,y)
    if not np.array_equal(issued,declared):raise RuntimeError("late commit")
    options=proposals(ref,k,issued,alt.committed)
    if not np.array_equal(alt.committed,options[0]):raise RuntimeError("default moved")
    x=record["x"].copy()
    # Task observation and action inputs are separated. Nothing from the command proposal
    # is needed for the current-state estimator.
    x[list(MASKED)]=0.
    vector=dict(x=x,prior=record["base"][:14],static=record["mechanics"][3:4],
          signal=y[6:].copy(),tare=ref["amp0"].copy(),split=record["split"],aux=record["aux"],
          act=action_input(ref,y,last,k,issued,options),forecast=predict_branches(model,record,ref,k,issued,options))
    return vector,issued,options,lim

def permitted(tr):
    # Pass only task, starting history and unloaded geometry to the online observer.
    return dict(geo=tr["geo"],ref=tr["ref"],tape=tr["tape"])

def emit_course(tr,z,j,c,setting,forks=True,sub=2):
    view=permitted(tr)
    est=SplitObserver(view,z,j)
    control=Delayed(view,z,j,"static",None,setting)
    w=World(tr,c,sub)
    features=[];labels=[];plan=[];actions=[]
    try:
        for k in range(LEN_D):
            y=w.sensed(k)
            obs,u,options,clip=causal_packet(est,control,k,y)
            state,theta,i=w.truth(k)
            trace=paired_after(w,tr["ref"],k,u,options,forks)
            features.append(obs)
            labels.append(dict(state=state,theta=theta,response=trace,
                         amp=i,clip=np.array(float(clip))))
            plan.append(u);actions.append(options[0])
    finally:w.reset_parameters()
    np.testing.assert_array_equal(np.stack(plan)[1:],np.stack(actions)[:-1])
    x,t=pack(features),pack(labels)
    if forks:
        # The nominal next command was committed before the next measurement.
        np.testing.assert_allclose(t["response"][:-1,1],t["response"][1:,0],atol=1.e-11,rtol=0.)
    return x,t

def build_courses(seed,i,split):
    spec=sample_setup(seed,i,split)
    tr=trial(seed,i,spec["program"],spec["surface"],strength=spec["strength"])
    coef,index=calibrate(tr)
    sessions=[];data=[];meta=[]
    for kind in spec["cases"]:
        c=perturbation(tr,seed,i,kind,split)
        x,t=emit_course(tr,coef,index,c,spec["settings"])
        if kind=="steady":ref_x,ref_t=x,t
        elif kind not in ("rough","missing"):
            stop=c["start"]+(1 if kind in ("servo","torque","varying")else 0)
            for name in x:
                np.testing.assert_array_equal(x[name][:stop],ref_x[name][:stop])
        if kind=="missing":assert not t["state"][:,0].any()
        sessions.append(x);data.append(t)
        meta.append([CASES_D.index(kind),c["start"],c["duration"]])
    plant.robot.cache_clear()
    return pack(sessions),pack(data),np.asarray(meta)
