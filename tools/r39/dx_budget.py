"""Evaluate incremental decisions around a physical feedback law.
The local inequality applies to an approximation of one actuator response, never to the hidden test plant.
"""
from mx_dxphasecal import *
from dx_phase import *
BUDGET_FILES=PC_FILES+("mx_dxphasecal.py","mx_dxphasetest.py","dx_budget.py",
          DIR/"dxphasecal/weights/done.json",DIR/"dxphasetest/summary/done.json")
GATE_NAMES=("base","unrestricted","slow05","late","positive","deadband","fixed","confidence","force_cap",
        "point_clip","point","cumulative","cumulative_cap","cumulative_late")
GATE_CASES=("steady","servo","meter","torque","mixture","varying","feedback_sensor")
class Reserve:
    def __init__(self):
        self.rms=np.zeros((2,6))
        self.peak=np.zeros((2,6))
    def bounds(self,basis,sensitivity,point):
        peak=abs(basis)if point else np.maximum(self.peak,abs(basis))
        limit=np.minimum(peak,np.sqrt(basis*basis+(0. if point else np.maximum(0.,self.rms))))
        lo=((-limit-basis)/sensitivity).max(0)
        hi=((limit-basis)/sensitivity).min(0)
        return np.minimum(lo,0.),np.maximum(hi,0.)
    def account(self,basis,sensitivity,delta):
        self.peak=np.maximum(self.peak,abs(basis))
        val=basis+sensitivity*delta
        self.rms+=basis*basis-val*val
        if self.rms.min()<-1.e-8 or (abs(val)-self.peak).max()>1.e-8:
            raise ArithmeticError("surrogate budget exceeded")
        return float(self.rms.min()),float((abs(val)-self.peak).max())

def closest(wanted,jac,lo,hi,clip_only=False):
    # Minimize ||J(actual-wanted)||^2 + .035^2 ||actual-wanted||^2 in a box containing zero.
    x=np.clip(wanted,lo,hi)
    if clip_only:return x
    G=jac.T@jac+.035**2*np.eye(6)
    err=x-wanted
    base=float(err@G@err)
    for _ in range(14):
        step=0.
        for i in range(6):
            q=x[i]-G[i]@err/G[i,i]
            q=min(max(q,lo[i]),hi[i])
            step=max(step,abs(q-x[i]));x[i]=q;err[i]=q-wanted[i]
        if step<1.e-11:break
    assert err@G@err<=base+1.e-12
    return x

class BudgetLoop:
    def __init__(self,view,coef,j,mode,weights):
        self.mode=mode;self.ref=view["ref"]
        self.a=PhaseLaw(view,coef,j,"dynamic",BASE_GAINS,weights,True)
        self.kp=plant.KP*(1.+.18*coef[1:7])
        self.bias=0.;self.shape=0.
        self.mixI=0.;self.budget=Reserve()
        self.active=mode in ("point","point_clip","cumulative","cumulative_cap","cumulative_late")
        self.edits=[]
    def calculate(self,k,y):
        a=self.a;p=a.pi;r=self.ref;goal=r["request"][50*k]
        u=p.committed.copy()
        packet=a.observer.read(k,y,p.last,p.integral)
        x=make_observation(packet,r,y)
        state,_,_=a.net.forward(x)
        theta=x["aux"][24]
        fast=float(x["aux"][23]);slow=float(state[0])
        # Current task signal is absent from the learned state input. It is allowed in feedback.
        alpha=.05 if self.mode=="slow05"else .20
        difference=slow-fast
        self.bias=(1.-alpha)*self.bias+alpha*difference
        self.shape=.80*self.shape+.20*(difference-self.bias)**2
        correction=self.bias
        if self.mode in ("late","cumulative_late"):
            correction*=float(ramp(50*k,970,250)*(1.-ramp(50*k,2160,220)))
        if self.mode=="base":correction=0.
        if self.mode=="positive":correction=max(0.,correction)
        if self.mode=="deadband":
            correction=np.sign(correction)*max(0.,abs(correction)-.05)
        if self.mode=="fixed":correction=.20*difference
        if self.mode=="confidence":
            correction*=np.clip((abs(self.bias)-.035)/(.055+np.sqrt(self.shape)),0.,1.)
        if self.mode in ("force_cap","cumulative_cap"):
            # Negative correction can increase pressure. Require evidence of a present deficit first.
            allowed=max(0.,goal[3]-.04-slow)
            correction=max(correction,-allowed/.46)
        estimate=fast+correction
        point=packet["p"]
        flag=a.advance(k,fast,point,theta)
        standard=p.committed.copy()
        e=estimate-goal[3]
        if 10<=k<54:self.mixI=float(np.clip(.992*self.mixI+np.clip(.46*e,-.38,.38),-2.8,2.8))
        else:self.mixI*=.72
        use=min(LC-1,k+1)
        candidate=standard+r["axis"][use]*(self.mixI-p.integral)
        # Shared feedforward terms cancel in the raw command difference. If the baseline
        # hit a stop, reconstruct the raw command before applying the alternative.
        if flag:
            g=1.+.7*np.sign(a.adjust)*max(abs(a.adjust)-.055,0.)
            raw=p.preview[k]+r["axis"][use]*self.mixI+.60*(r["map"][:,:2]@(goal[:2]-point[:2]))
            candidate=raw+np.clip((1./g-1.)*a.offset[use],-.018,.018)
        proposed,limited=clip_command(candidate,u,r["q"])
        delta=proposed-standard
        final=delta
        minimum=0.;violation=0.
        if self.active:
            gain=self.kp*(1.+float(np.clip(a.adjust,-.32,.32)))
            response=np.stack((gain/plant.KT,gain))
            baseline=np.stack((y[6:],state[8:14]))+response*(standard-u)
            lo,hi=self.budget.bounds(baseline,response,self.mode in ("point_clip","point"))
            cap=max(1.e-12,float(abs(delta).max()))
            lo=np.maximum.reduce((lo,-cap*np.ones(6),u-.025-standard,r["q"]-.12-standard))
            hi=np.minimum.reduce((hi,cap*np.ones(6),u+.025-standard,r["q"]+.12-standard))
            lo=np.minimum(lo,0.);hi=np.maximum(hi,0.)
            jac=a.geom.terms(y[:6])[3]
            final=closest(delta,jac,lo,hi,self.mode=="point_clip")
            minimum,violation=self.budget.account(baseline,response,final)
        p.committed=standard+final
        self.edits.append((correction,abs(delta).max(),abs(final).max(),np.linalg.norm(final-delta),minimum,violation))
        return u,bool(limited),estimate,int(abs(final).max()>1.e-8)

def run_budget(tr,z,j,c,mode,weights,sub=2,log=False):
    c0=BudgetLoop(permitted(tr),z,j,mode,weights)
    w=LoadDependent(tr,c,sub)
    sent=[];values=[];force=[];changes=[];clips=[]
    try:
        for k in range(LC):
            old=c0.a.pi.committed.copy()
            u,clip,f,changed=c0.calculate(k,w.sensed(k))
            if not np.array_equal(old,u):raise ValueError("commit")
            values.append(w.advance(k,u))
            sent.append(u);force.append(f);clips.append(clip);changes.append(changed)
    finally:w.reset_parameters()
    wire=np.stack(sent)
    assert abs(np.diff(wire,axis=0)).max()<.02500001 and abs(wire-tr["ref"]["q"]).max()<.12000001
    data=(np.vstack(values),np.array(force),np.r_[False,clips[:-1]],np.r_[False,changes[:-1]],wire)
    metrics=evaluate_contact(tr["ref"],data)
    edits=np.array(c0.edits)[:-1]
    profile=np.r_[abs(edits[:,0]).mean(),edits[:,1:4].mean(0),edits[:,4].min(),edits[:,5].max()]
    if log:return metrics,profile,data
    return metrics,profile
