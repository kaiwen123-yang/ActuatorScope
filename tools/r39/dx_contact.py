"""Zero hardware. Synthetic touch, slide and lift-off after a natural driver calibration.
The sensor packet carries only joint position, current, prior inputs and known task information.
"""
from dx_latent import *
from dx_ratemetrics import ResponseArm

CF=DEEPFILES+("dx_contact.py",)
MSEC=3200
LC=MSEC//50
FOCUS=slice(20,46)
FREQ=2.
C_DRIVER=("memory","rate","play","reversal")
C_MATERIALS=("linear","stiffen","spatial")
def surface_code(family):
    code=hidden_source("reversal")if family=="reversal"else source()
    line="F=depth>0?positive(e[3]*depth-e[4]*v[2]):0;"
    assert code.count(line)==1
    return code.replace(line,"""// Static spring plus optional depth and spatial variation.
            // Surface slopes and tangential friction are absent in this isolated vertical test.
            const double nx=e[6]==0.?0.:std::tanh((tip[0]-e[7])*e[8]);
            double kk=e[3]*(1.+e[6]*nx);
            F=depth>0?positive(kk*depth*(1.+e[5]*depth/.003)-e[4]*v[2]):0;""")

@lru_cache(None)
def surface_fn(family):return compiled(surface_code(family),True)

def terrain(seed,i,material,center,sign):
    rng=np.random.default_rng([seed,i,740])
    k=rng.uniform(400.,1550.);c=rng.uniform(3.,16.)
    offset=rng.uniform(-.0018,.0018)
    plane=center[2]-.005+offset
    e=env_for(1,MSEC+1,plane,k,c)
    assert material in C_MATERIALS
    if material=="stiffen":e[:,5]=rng.uniform(.28,.86)
    if material=="spatial":
        e[:,6]=rng.choice([-1.,1.])*rng.uniform(.30,.62)
        e[:,7]=center[0]+sign*.006
        e[:,8]=sign/.0012
    return e

def force_label(geo,state,e):
    _,_,_,J,p=geo.terms(state[12:18],state[18:24])
    k=e[3]*(1.+e[6]*np.tanh((p[0]-e[7])*e[8]))
    depth=e[2]-p[2]
    return max(0.,k*depth*(1.+e[5]*depth/.003)-e[4]*float(J[2]@state[18:24]))if depth>0 else 0.

def targets(t,center,sign,strength=FREQ):
    approach=ramp(t,100,550)
    leave=ramp(t,2560,480)
    v=strength*(ramp(t,540,460)-ramp(t,2300,400))
    x=center[0]+sign*.012*ramp(t,1000,1300)
    y=np.broadcast_to(center[1],np.shape(t))
    z=center[2]-.005*approach+.009*leave-v/900.
    return np.stack([x,y,z,v],axis=-1)

def context(d,geo,last,y0,sign,strength=FREQ):
    # Target and feedforward are relative to the measured clearance pose, never the true plane.
    q=y0[:6]
    _,g,_,j,c=geo.terms(q)
    req=targets(np.arange(MSEC),c,sign,strength)
    refs=[];base=[];axes=[];pre=q.copy()
    for x,fd in zip(req[::50,:3],req[::50,3]):
        qr=geo.ik(x,pre)
        _,b,_,J,_=geo.terms(qr)
        # Anchor to observed starting setpoint; the current payload support is not added twice.
        f=last+(qr-q)+COMPLIANCE*(b-g-J[2]*fd)
        refs.append(qr.copy());base.append(f);axes.append(COMPLIANCE*J[2])
        pre=qr
    return dict(q=d["q"].copy(),start=q.copy(),amp0=y0[6:].copy(),last=last.copy(),m0=d["m0"],
                center=c.copy(),request=req,nominal=c[2]-.005,qr=np.stack(refs),
                base=np.stack(base),axis=np.stack(axes),map=geo.invJ(j))

def trial(seed,i,family,material,sub=2,shared=None,strength=FREQ):
    # Reuse all actual positions and commands in the pre-recorded 2.4 s arm motion.
    if shared is None:shared=common(seed,i,0)
    d,sim,s,past,e,noiseq=prefix9(seed,i,family,0,shared,sub)
    trace,u,_=issue(d,sim,s,e,noiseq,full=False)
    tape=np.vstack([d["u"][:P],u])
    assert tape.shape==(N,6)
    sim.fn=surface_fn(family)
    eta=np.random.default_rng([seed,i,976]).normal(size=(LC+1,12))*NOISE
    y0=sim.x[OBS]+eta[0]
    sign=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    geo=shared[0];co=compile_geo(d)
    ref=context(d,geo,tape[-1],y0,sign,strength)
    real=terrain(seed,i,material,ref["center"],sign)
    assert force_label(geo,sim.x,real[0])==0.
    return dict(d=d,geo=geo,co=co,ref=ref,tape=tape,sim=sim,initial=sim.state(),noise=eta,real=real)

def calibrate(tr):
    d,g,co=tr["d"],tr["geo"],tr["co"]
    pack0=filter_bank(d,co,g,True)
    # Use same one-cut hard model as the earlier motion forecast, no fitted force label.
    return decide(compact(pack0),"hard")

def restoring(z,j,q,tape):
    o=ResponseArm(q,z,j,True)
    o.step(np.repeat(tape,50,axis=0),env_for(0,50*len(tape)))
    return o

class ForceState:
    """Unknown external normal disturbance, independent of any surface material lookup."""
    def __init__(self,ctx,z,j,geo,tape,anchor=1.):
        self.anchor=anchor
        self.obs=restoring(z,j,ctx["q"],tape)
        self.geo=geo
        self.m=.39+.21*z[0]
        self.weight=plant.robot(.3);self.data=mj.MjData(self.weight)
        self.hold=0.
        self.aa=(np.arange(50)+.5)*.02
        self.e=env_for(1,50,-3.,0.,0.)
        self.last=ctx["start"]
        self.weights=np.repeat([.0010,.090] if anchor else [.00024,.028],6)
        self.f_last=0.

    def state(self):
        return self.obs.state(),self.hold,self.last.copy(),self.f_last

    def restore(self,pack0):
        self.obs.restore(pack0[0]);self.hold=pack0[1];self.last=pack0[2];self.f_last=pack0[3]

    def observe(self,y,prev,k):
        o=self.obs
        pos,cur=y[:6],y[6:]
        w=(pos-self.last)/.05
        M,g,b,J,p=self.geo.terms(pos,w)
        h=(plant.terms(self.weight,self.data,pos,w)[1]-g)/.3
        j=J[2]
        static=j@(g+self.m*h-plant.KT*cur)/(j@j+1.e-8)
        kinematic=j@(g+self.m*h+(self.geo.model.dof_damping+plant.BA)*w-plant.KT*cur)/(j@j+1.e-8)
        if k==0:
            e=y-o.x[OBS]
            rate=np.zeros(2);sigma=np.zeros(2)
            f=mean=0.
            innov=e/self.weights;res=innov
        else:
            start=o.state()
            def run(line):
                o.restore(start)
                self.e[:,1]=-line
                o.step(prev,self.e)
                return o.x[OBS]
            base=run(self.hold)
            B=np.stack([run(self.hold+1.-self.aa)-base,run(self.hold+self.aa)-base],axis=1)
            H=B/self.weights[:,None]
            innov=(y-base)/self.weights
            if self.anchor:
                # During sustained contact a noisy endpoint estimate cannot integrate a persistent bias.
                tau_ref=np.array([self.hold,np.clip(static,0.,9.)])
                penalty=np.diag([24.,36.])*self.anchor
            else:
                tau_ref=np.full(2,self.hold);penalty=np.diag([3.,.7])
            cov=np.linalg.inv(H.T@H+penalty)
            correction=cov@(H.T@innov+penalty@(tau_ref-self.hold))
            knots=np.clip(self.hold+correction,0.,9.)
            rate=knots-self.hold
            sigma=np.sqrt(np.diag(cov))
            f=knots[1];mean=knots.mean()
            z=run(knots[0]+self.aa*(f-knots[0]))
            e=y-z;res=e/self.weights
        # Common shift of motor and joint coordinates keeps elastic extension intact.
        o.x[12:18]+=.63*e[:6];o.x[:6]+=.63*e[:6]
        o.x[24:30]+=.7*e[6:]
        tau=plant.K*(o.x[:6]-o.x[12:18])+o.args[0][12:18]*(o.x[6:12]-o.x[18:24])
        projected=j@(g+self.m*h+self.geo.model.dof_damping*w-tau)/(j@j+1.e-8)
        z=np.r_[f,mean,self.hold,static,kinematic,projected,rate,sigma,innov,res,tau,o.x[18:24]]
        self.last=pos.copy();self.hold=f
        return z,p

def policy(ref,k,pos,p,last,f,integral,gain=.28,bias=0.):
    target=ref["request"][50*k]
    diff=target[:2]-p[:2]
    slope=np.r_[diff,0.]
    if k>=10 and k<54:
        err=f-target[3]
        integral=np.clip(.992*integral+np.clip(gain*err,-.38,.38),-2.8,2.8)
    else:integral*=.72
    # Same kinematic lateral correction and same low-level law for all observer choices.
    u=ref["base"][k]+ref["axis"][k]*(integral+bias)+.20*(ref["map"]@slope)
    c,flag=clip_command(u,last,ref["q"])
    return c,float(integral),flag

def pilots(seed,i,family,material,control="observer",anchor=1.):
    tr=trial(seed,i,family,material)
    z,j=calibrate(tr)
    est=ForceState(tr["ref"],z,j,tr["geo"],tr["tape"],anchor)
    sim=tr["sim"];ref=tr["ref"];last=ref["last"]
    a=[];integral=0.;meas=[]
    for k in range(LC):
        y=sim.x[OBS]+tr["noise"][k]
        feature,p=est.observe(y,last,k)
        f0=force_label(tr["geo"],sim.x,tr["real"][50*k])
        meas.append([f0,feature[0],feature[3],feature[5],integral])
        estimate=dict(observer=feature[0],gravity=feature[3],true_label=f0,none=0.)[control]
        last,integral,flag=policy(ref,k,y[:6],p,last,estimate,integral,gain=.28 if control!="none"else 0.)
        a.append(sim.step(last,tr["real"][50*k:50*k+50]))
    v=np.vstack(a)
    read=np.array(meas)
    np.testing.assert_allclose(v[::50,50],read[:,0],atol=1.e-10)
    return tr,v,read
