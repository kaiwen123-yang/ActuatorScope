"""An unseen spatial transition, identical contact response before the tool reaches it.
The controller observes only its own joint telemetry. Never select a policy from the hidden front parameters.
"""
from dx_surfacefold import *
from dx_phase import *
from dx_duocontrol import BASE_GAINS
from dx_dynamic import compiled
from mx_dxphasecal import read_models
FRONT_MODES=("level","softer","harder")
FRONT_STUDY=(("balanced","fixed",0),("local","fixed",0),("local","fixed",1),
        ("balanced","fixed",1),("balanced","fixed",2),("balanced","fixed",-1),
        ("balanced","curve",0),("balanced","curve",1),("balanced","delay",0),("balanced","delay",1),
        ("balanced","grid",0),("balanced","packet",0),("balanced","oracle",0),("balanced","oracle",1))
FRONT_METHOD=tuple(f"{a}_{b}_{c}"for a,b,c in FRONT_STUDY)
FRONT_FILES=HN_FILES+("dx_front.py","mx_dxphasecal.py","dx_phase.py","dx_surfacepath.py","dx_surfacefold.py",
               "mx_dxsurfacecpu.py","mx_dxinvert.py","dx_invert.py","mx_dxphasetest.py",DIR/"dxsurfacecpu/weights/done.json")
@lru_cache(None)
def spatial_kernel(family):
    body=surface_code(family)
    old="const double nx=e[6]==0.?0.:std::tanh((tip[0]-e[7])*e[8]);"
    assert body.count(old)==1
    body=body.replace(old,"""const double a=std::clamp((tip[0]-e[7])*e[8],0.,1.);
            const double nx=a*a*(3.-2.*a);""")
    return compiled(body,True)
def front_wave(x,meta):
    change=np.clip((x-meta[1])*meta[2],0.,1.)
    return 1.+meta[0]*change**2*(3.-2.*change)
def front_setup(seed,i):
    mode=C_DRIVER[i%4]
    t=trial(seed,i,mode,"linear")
    t["sim"].fn=spatial_kernel(mode)
    z,j=calibrate(t)
    sign=np.sign(t["ref"]["request"][-1,0]-t["ref"]["center"][0])
    rng=np.random.default_rng([seed,i,3467])
    distance=rng.uniform(.003,.006)
    meta=np.array([rng.uniform(.28,.58),t["ref"]["center"][0]+sign*distance,sign/rng.uniform(.002,.004)])
    return t,z,j,meta
def depth2(k,b):
    return (4./k)/(1.+np.sqrt(1.+8.*b/(k*.003)))

def equivalent(y,v,z,h,b,c):
    amount=np.clip(y+c*v,.2,5.)
    d=max(h-z,.00030)
    return float(np.clip(amount/(d*(1.+b*d/.003)),200.,3100.))

class ChangeTracker:
    def __init__(self,regime,head):
        self.regime=regime
        self.model=head
        self.z=[];self.v=[];self.f=[]
        self.level=[];self.extra=0.
    def step(self,k,vec,z,v,f,privileged=None):
        if self.regime=="fixed":return 0.
        if self.regime=="oracle":
            assert privileged is not None
            raw=privileged
        else:
            assert privileged is None
            self.z.append(z);self.v.append(v);self.f.append(f)
            if k<=19:self.model.add(vec)
            if k<19:return 0.
            if k==19:
                a=envelope_fit(0.,np.asarray(self.z),np.asarray(self.v),np.asarray(self.f),"observer_pair")
                context=np.r_[a["model"],a["spread"],a["mode"]]
                h,stiff,c,b=a["model"]if self.regime=="grid"else self.model.surface(context)
                self.params=h,c,b
                self.initial=equivalent(f,v,z,h,b,c)
                self.ratio=0.
            h,c,b=self.params
            item=equivalent(f,v,z,h,b,c)
            self.level.append(float(np.clip(np.log(item/self.initial),-1.,1.)))
            i=max(0,len(self.level)-(3 if self.regime=="delay"else 1))
            self.ratio=.60*self.ratio+.40*self.level[i]
            raw=depth2(self.initial,b)-depth2(self.initial*np.exp(self.ratio),b)
        amount=.42*float(raw)*float(ramp(50*k,960.,220.)*(1.-ramp(50*k,2160.,340.)))
        target=float(np.clip(amount,-.00085,.00085))
        self.extra=float(np.clip(target,self.extra-.00022,self.extra+.00022))
        return self.extra

def run_front(tr,z,j,hidden,scene,choice,models,surfaces,sub=2,trace=False):
    estimator,regime,lead=choice
    ctrl=PhaseLaw(permitted(tr),z,j,"dynamic",BASE_GAINS,models,True)
    ref=tr["ref"];sim=tr["sim"];sim.restore(tr["initial"]);sim.sub=sub
    law=hidden.copy()
    law[0]*={"level":0.,"softer":-1.,"harder":1.}[scene]
    material=tr["real"].copy();material[:,6:9]=law
    tag="packet_curve"if regime=="packet"else "grid_curve"
    update=ChangeTracker(regime,SurfaceFilter(tag,surfaces[tag]))
    history=[];issued=[];press=[];estimate=[];qdelta=[];corr=0.;limits=[]
    for k in range(LC):
        pi=ctrl.pi;u=pi.committed.copy()
        y=sim.x[OBS]+tr["noise"][k]
        q=ctrl.observer.read(k,y,pi.last,pi.integral)
        obs=make_observation(q,ref,y)
        state=ctrl.net.forward(obs)[0]
        vec,height,v,f=surface_features(obs,state)
        fast=obs["aux"][23]
        corr=.8*corr+.2*(f-fast)
        signal=fast+(corr if estimator=="balanced"else 0.)
        flag=ctrl.advance(k,float(signal),q["p"],obs["aux"][24])
        # Registration is only for the diagnostic oracle. No true surface enters the other controllers.
        if regime=="oracle":
            qx=ref["request"][min(MSEC-1,int((k+2.2)*50)),0]
            ratio=front_wave(qx,law)
            privileged=depth2(material[0,3],0.)-depth2(material[0,3]*ratio,0.)
        else:privileged=None
        dz=update.step(k,vec,height,v,f,privileged)
        h=min(MSEC-1,int((k+2.2)*50))
        early=min(MSEC-1,h+50*abs(lead))
        dx=np.sign(lead)*(ref["request"][early,0]-ref["request"][h,0])
        new=pi.committed+ref["map"]@np.array([dx,0.,dz])
        pi.committed,limited=clip_command(new,u,ref["q"])
        if not np.array_equal(pi.last,u):raise RuntimeError("delayed control")
        history.append(sim.step(u,material[50*k:50*k+50]))
        limits.append(flag or limited);issued.append(u)
        press.append(signal);estimate.append(f);qdelta.append(dz)
    values=np.vstack(history);wire=np.stack(issued)
    assert np.max(abs(np.diff(wire,axis=0)))<.02500001
    assert abs(wire-ref["q"]).max()<.12000001
    rec=(values,np.array(press),np.r_[False,limits[:-1]],np.zeros(LC),wire)
    score=evaluate_contact(ref,rec)
    frac=(values[:,44]-law[1])*law[2]
    onset=np.flatnonzero(frac>0.)
    t=int(onset[0])if len(onset)else MSEC
    high=values[1000:2300,50]
    window=values[1300:2300,50]-2.
    extra=np.array([t,rms(window),high.max(),high.min(),abs(window).max(),
                  np.max(abs(np.array(qdelta)))*1.e3,rms(np.array(estimate)[20:46]-values[1000:2300:50,50])])
    if trace:return np.r_[score,extra],rec
    return np.r_[score,extra]
