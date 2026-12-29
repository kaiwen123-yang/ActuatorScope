"""Causal baselines. No hidden plant state or future disturbance in the controller."""
from mx_tasks import *

GROUPS={
    "pad":("feedback","update","filtered","damped","preview"),
    "brake":("direct","gravity","history","lead","bank","calibrated"),
    "lift":("gravity","retain","update","kinetic","smooth"),
    "pull":("fixed","preset","online","slow","guard")
}

class Law:
    sensor=False
    def __init__(self,g,kind):
        self.g=g
        self.kind=kind
        self.last=self.prev=g.q0.copy()
        self.estimate=0.

    def send(self,raw,q,aux=0.,radius=.12,slew=.025):
        u,clip=clip_command(raw,self.last,self.g.q0,radius,slew)
        self.last=u
        self.prev=q.copy()
        return u,clip,[self.estimate,aux]

    def load(self,q,amps,axis=Z):
        _,bias,_,J,p=self.g.terms(q)
        j=axis@J
        r=j@(plant.KT*amps-bias)/(j@j+1.e-6)
        return r,j,p

class Pad(Law):
    def __init__(self,g,kind,target,sensor,rate=.90,k0=900.,true_load=None):
        super().__init__(g,kind)
        self.target=target.copy()
        self.sensor=sensor
        self.I=0.
        self.fprev=0.
        self.rate=rate
        self.k0=k0
        self.true_load=true_load
        if kind=="preview":
            self.model=Arm(g.q0,np.zeros((2,6)),sub=2)

    def act(self,t,q,amps,seen):
        r,j,p=self.load(q,amps)
        d=self.g.p0[2]-p[2]
        f=seen if self.sensor else self.k0*max(d,0.)
        fd=self.target[t]
        er=f-fd
        desired=self.g.q0-self.g.inv[:,2]*(fd/self.k0)
        _,bias,_,J,_=self.g.terms(desired)
        base=desired+COMPLIANCE*(bias-self.g.g0)
        v=COMPLIANCE*J[2]
        if self.kind=="filtered":
            # Measure how far an extra pressure-only low-pass path gets.
            self.estimate=.72*self.estimate+.28*f
        elif self.kind!="feedback":
            self.estimate=.72*self.estimate+.28*np.clip(f+r,0.,8.)
        if self.true_load is not None:self.estimate=float(self.true_load[t])
        prev=self.I
        self.I=np.clip(prev+self.rate*er,-6.,6.)
        cmd=base+v*(self.estimate-fd+self.I)
        if self.kind=="damped":
            # Remaining positive correction is limited while measured force recovers.
            delta=np.clip(self.rate*er+.42*(f-self.fprev),-.42,.42)
            self.I=np.clip(.95*prev+delta,-4.,4.)
            cmd=base+v*(self.estimate-fd+self.I)
            sent,limited=clip_command(cmd,self.last,self.g.q0)
            if limited:self.I=np.clip(self.I+.65*((sent-cmd)@v)/(v@v+1e-12),-4.,4.)
        if self.kind=="preview":
            # Candidate first increments selected by forward simulation; no true servo data.
            w=(q-self.prev)/.05
            stiffness=self.k0
            if self.sensor and d>.0005:
                stiffness=np.clip((f+5.*(j@w))/d,450,1600)
            sim=self.model
            s=np.r_[q+plant.KT*amps/plant.K,w,q,w,amps,self.g.p0[2],0.]
            e=env_for(1,100,self.g.p0[2],stiffness,5.)
            e[:,1]=self.estimate
            candidates=[]
            goal=self.target[t:min(len(self.target),t+100)]
            if len(goal)<100:goal=np.pad(goal,(0,100-len(goal)),mode="edge")
            for inc in (0.,-.3,.3,-.75,.75):
                change=np.clip(self.I+inc,-6.,6.)
                action,_=clip_command(base+v*(self.estimate-fd+change),self.last,self.g.q0)
                sim.restore((s,np.tile(self.last,(len(sim.old),1))))
                z=sim.step(action,e)
                err=z[:,50]-goal
                deficit=abs(z[-1,50]-goal[-1])
                loss=np.mean(err**2)+.25*deficit**2+1.5*max(0.,max(z[:,57])-2.1)**2
                loss+=.012*np.mean(np.sum(((z[:,44:46]-self.g.p0[:2])*1000)**2,1))
                hard=bool(z[:,71].any() or np.max(z[:,65:71]/plant.CAP)>1.0 or
                          np.max(z[:,59:65]/plant.IMAX)>.95)
                candidates.append(((hard,loss+.030*inc**2),change))
            self.I=min(candidates,key=lambda a:a[0])[1]
            cmd=base+v*(self.estimate-fd+self.I)
        self.fprev=f
        return self.send(cmd,q,f)

class Brake(Law):
    def __init__(self,g,kind,path,true_mass=None):
        super().__init__(g,kind)
        self.path=path.copy()
        self.true_mass=true_mass
        self.model=plant.robot(.3)
        self.data=mj.MjData(self.model)
        self.est=[]
        if kind=="bank":
            self.grid=np.arange(9)/10.
            self.bank=[Arm(g.q0,np.zeros((2,6)),mass=m) for m in self.grid]
            self.loss=np.zeros(len(self.grid))
            self.e=env_for(0,50)

    def act(self,t,q,amps,seen):
        m=self.kind
        if 200<=t<500:
            # Static 300 g unit response at a known nominal attachment location.
            _,g,_,_,_=self.g.terms(q)
            h=(plant.terms(self.model,self.data,q,ZERO)[1]-g)/.3
            self.est.append(np.clip((plant.KT*amps-g)@h/(h@h+1.e-9),0.,.85))
        if self.est:self.estimate=np.median(self.est)
        if m=="bank":
            if 0<t<=500:
                for j,sim in enumerate(self.bank):
                    sim.step(self.last,self.e)
                    self.loss[j]+=np.sum(((q-sim.x[12:18])/.008)**2+((amps-sim.x[24:30])/.35)**2)
            if t>=500:
                z=np.exp(-.1*(self.loss-self.loss.min()))
                self.estimate=z@self.grid/z.sum()
        if self.true_mass is not None:self.estimate=self.true_mass
        if t<500:return self.send(self.g.q0,q)
        mass=0. if m in ("direct","gravity") else self.estimate
        at=lambda offset:self.path[np.clip(t+offset,0,len(self.path)-1)]
        r=at(0)
        if m=="direct":return self.send(r,q)
        lead=m in ("lead","calibrated","bank","other")
        # Preview of task reference is legal. Includes nominal damping and acceleration.
        qr=at(25) if lead else r
        v=(at(35)-at(15))/.02 if lead else ZERO
        a=(at(35)-2*qr+at(15))/.01**2 if lead else ZERO
        M0,g0,_,_,_=self.g.terms(qr,v)
        M1,g1,_,_,_=plant.terms(self.model,self.data,qr,v)
        M=M0+(M1-M0)*(mass/.3)
        h=g0+(g1-g0)*(mass/.3)
        tau=h+M@a+self.g.model.dof_damping*v
        raw=qr+COMPLIANCE*(tau-self.g.g0)
        if lead:raw+=((plant.KD+plant.BA)*v+plant.JROT*a)/plant.KP
        if m=="other":raw+=.22*(r-q)
        return self.send(raw,q)

class Lift(Law):
    def __init__(self,g,kind,path,sensor):
        super().__init__(g,kind)
        self.sensor=sensor
        self.path=path.copy()
        self.bench=[]
        self.carry=0.
        self.previous_w=ZERO
    def act(self,t,q,amps,seen):
        raw,j,p=self.load(q,amps)
        w=(q-self.prev)/.05
        a=(w-self.previous_w)/.05
        self.previous_w=w
        if self.kind=="kinetic" and not self.sensor:
            M,h,_,_,_=self.g.terms(q,w)
            raw-=j@(M@a+h-self.g.terms(q)[1]+self.g.model.dof_damping*w)/(j@j+1.e-6)
        obs=seen if self.sensor else raw
        if self.kind!="gravity":
            if 1350<=t<1800:self.bench.append(obs)
            if self.bench:self.carry=np.clip(np.median(self.bench),0,8)
            new=np.clip(obs,-3.,8.)
            alpha=.28 if self.kind!="smooth" else .12
            self.estimate=(1-alpha)*self.estimate+alpha*new
            if self.kind=="retain" and t>=1800:self.estimate=self.carry
        r=self.path[t]
        raw_u=self.g.compensate(r,-Z*self.estimate)
        if self.kind=="other":raw_u+=.2*(r-q)
        return self.send(raw_u,q,obs)

def static(g,q,axis,force):
    _,bias,_,J,_=g.terms(q)
    return np.max(abs(bias-J.T@axis*force)/plant.CAP)

def poses(g,axis,force):
    # Fixed deterministic posture bank, restoring the same task point by damped IK.
    q=g.q0;P=np.eye(6)-np.linalg.pinv(g.J0)@g.J0
    lo,hi=g.model.jnt_range.T
    poses=[q.copy()]
    for h in P.T:
        if np.linalg.norm(h)<1e-5:continue
        for s in (-1.,1.):
            test=g.ik(g.p0,q+s*.145*h/np.linalg.norm(h))
            if ((test>lo+.04)&(test<hi-.04)).all() and np.max(abs(test-q))<=.18:
                if np.linalg.norm(g.terms(test)[4]-g.p0)<2.e-6:poses.append(test)
    return min(poses,key=lambda r:static(g,r,axis,force)),len(poses)

class Pull(Law):
    def __init__(self,g,kind,axis,target,sensor):
        super().__init__(g,kind)
        self.sensor=sensor
        self.axis=axis.copy()
        self.target=target.copy()
        self.pose,self.size=poses(g,axis,max(target)) if kind!="fixed" else (g.q0,1)
        self.bias=0.;self.off=False
        self.lastforce=0.
    def act(self,t,q,amps,seen):
        r,j,p=self.load(q,amps,self.axis)
        obs=seen if self.sensor else np.clip(-r,0.,24.)
        self.estimate=.45*self.estimate+.55*obs
        if self.kind=="preset":factor=ramp(t,0,800)
        elif self.kind=="fixed":factor=0.
        else:factor=ramp(t,1050,1300 if self.kind=="slow" else 900)
        factor*=1-ramp(t,2950,700)
        pose=self.g.q0+factor*(self.pose-self.g.q0)
        # Only current setpoint and past sensor. A fall may trigger a load cancellation.
        fd=self.target[t]
        if self.kind=="guard" and self.lastforce>4. and obs<.2*self.lastforce:
            self.off=True;self.bias=0.
        self.lastforce=obs
        self.bias=np.clip(self.bias+.4*(obs-fd),-14.,14.)
        f=0. if self.off else max(0.,fd-self.bias)
        raw=self.g.compensate(pose,self.axis*f)
        if self.kind=="other":raw+=.08*(pose-q)
        return self.send(raw,q,obs,.32,.036)

def controller(tr,method,sensor=False,rate=.9,k0=900.,oracle_W=False):
    g=Geometry(tr.q0)
    if tr.task=="pad":return Pad(g,method,tr.target[:,3],sensor,rate,k0,tr.e[:,1].copy() if oracle_W else None)
    if tr.task=="lift":return Lift(g,method,tr.ref,sensor)
    if tr.task=="pull":return Pull(g,method,tr.axis,tr.target[:,3],sensor)
    if tr.task=="brake":
        assert not sensor
        return Brake(g,method,tr.ref,tr.mass if method=="calibrated" else None)
    raise ValueError(tr.task)
