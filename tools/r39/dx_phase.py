"""Is instantaneous accuracy the measure an integral loop needs? Full 50-ms signal ablations.
'truth' and 'future' are explicitly privileged simulator interventions and never deployment candidates.
"""
from dx_duocontrol import *
from dx_cache import CachedReadout,cache_models,CACHE_FILES
from dx_temporal import LoadDependent,curve,WAVEFILES
PHASE_FILES=HFILES+CACHE_FILES+WAVEFILES+("mx_dxduocontrol.py","dx_phase.py","mx_dxcache.py",
      DIR/"dxduocontrol/summary/done.json",DIR/"dxcache/weights/done.json")
QGRID=tuple(product((.60,1.20,1.80),(.16,.28,.46),(.60,),(0.,.22)))
Q_NAMES=("static","truth","future","physical","local","plain","ridge_split","gate_linked",
           "attention","dynamic","mixed")
Q_MODES=("steady","servo","torque","meter","movement","mixture","rough","varying","feedback_sensor")
Q_FIELDS=("mean_error_N","within_N","slide_mean_N","slide_within_N","measured_tracking_N",
          "gain_factor","estimated_bias_N","tracking_bias_N","force_change_N","correction_rms")
def make_observation(rec,ref,y):
    x=rec["x"].copy();x[list(MASKED)]=0.
    return dict(x=x,signal=y[6:],tare=ref["amp0"],prior=rec["base"][:14],static=rec["mechanics"][3:4],
           split=rec["split"],aux=rec["aux"],act=np.zeros(34),forecast=np.zeros((4,16)))

def policy_diagnostics(data,ref):
    # Exact decomposition for the uniformly spaced 1-ms samples of each 50-ms block.
    v,f,flags,change,command=data
    y=v[:,50];r=ref["request"][:,3]
    err=(y-r).reshape(LC,50)
    mean=err.mean(1);noise=err-mean[:,None]
    s=np.s_[20:46]
    diag=[]
    for a in (slice(None),s):
        b=rms(mean[a]);d=rms(noise[a])
        if abs((b*b+d*d)-np.mean(err[a]*err[a]))>1.e-9:raise ArithmeticError("decomposition")
        diag.extend([b,d])
    truth=err[s,0]
    sensed=f[s]-r[::50][s]
    effective=(sensed@truth)/max(1.e-12,truth@truth)
    return np.r_[diag,rms(sensed),effective,(sensed-truth).mean(),truth.mean(),
                 rms(np.diff(f[s])),rms(np.diff(command,axis=0))]

class PhaseLaw:
    def __init__(self,view,z,j,name,params,nets,scale=False):
        self.key=name;self.ref=view["ref"];self.geom=view["geo"]
        self.pi=Delayed(view,z,j,"static",None,params)
        self.observer=None;self.net=None
        self.moving_bias=0.;self.adjust=0.
        if name not in ("static","truth","future"):
            self.observer=SplitObserver(view,z,j)
            if name in ("attention","dynamic","mixed"):
                weights=nets[1]["gate_features"]if name=="attention"else nets[2]
                self.net=CachedReadout("gate_features",weights)
            else:self.net=Predictor(name,nets[0])
        self.offset=gravity_tape(self.pi,z)if scale else None
    def read(self,k,y):
        p=self.pi
        f,point=static_force(self.geom,p.pair,p.mass,y)
        factor=0.
        if self.observer is not None:
            r=self.observer.read(k,y,p.last,p.integral)
            frame=make_observation(r,self.ref,y)
            state,_,theta=self.net.forward(frame)
            f=float(state[0])
            if self.key=="mixed":
                # Use the identified mechanism for rapid changes, reject steady bias with a slow correction.
                local=float(frame["aux"][23])
                self.moving_bias=.80*self.moving_bias+.20*(f-local)
                f=local+self.moving_bias
            factor=float(frame["aux"][24])
        return f,point,factor
    def advance(self,k,sample,point,theta):
        p=self.pi;ref=self.ref
        r=ref["request"][50*k]
        u=p.committed.copy()
        if self.key=="future":
            err=sample-ref["request"][50*k:50*k+50,3].mean()
        else:err=sample-r[3]
        if 10<=k<54:
            inc=p.ki*err+p.diff*(err-p.previous_error)
            p.integral=float(np.clip(.992*p.integral+np.clip(inc,-.38,.38),-2.8,2.8))
        else:p.integral*=.72
        nextk=min(k+1,LC-1)
        raw=p.preview[k]+ref["axis"][nextk]*p.integral
        raw+=p.lateral*(ref["map"][:,:2]@(r[:2]-point[:2]))
        if self.offset is not None:
            self.adjust=.50*self.adjust+.50*np.clip(.22*theta,-.50,.50)
            g=1.+.7*np.sign(self.adjust)*max(abs(self.adjust)-.055,0.)
            raw+=np.clip((1./g-1.)*self.offset[nextk],-.018,.018)
        p.committed,flag=clip_command(raw,u,ref["q"])
        p.last=u;p.previous_error=err;p.step+=1
        return flag

def operate_phase(tr,z,j,c,name,settings,nets,sub=2,scale=False,record=False):
    a=PhaseLaw(permitted(tr),z,j,name,settings,nets,scale)
    environment=LoadDependent(tr,c,sub)
    observations=[];sent=[];clips=[];steps=[]
    try:
        for k in range(LC):
            u=a.pi.committed.copy()
            y=environment.sensed(k)
            f,p,weight=a.read(k,y)
            # Only the two named diagnostics may use any force from the actual simulator.
            if name in ("truth","future"):
                v=environment.advance(k,u)
                f=float(v[0,50]if name=="truth"else v[:,50].mean())
                clip=a.advance(k,f,p,weight)
            else:
                clip=a.advance(k,f,p,weight)
                v=environment.advance(k,u)
            if not np.array_equal(a.pi.last,u):raise RuntimeError("commit")
            steps.append(v);observations.append(f);clips.append(clip);sent.append(u)
    finally:environment.reset_parameters()
    d=np.stack(sent)
    assert abs(np.diff(d,axis=0)).max()<.02500001
    raw=(np.vstack(steps),np.array(observations),np.r_[False,clips[:-1]],np.zeros(LC),d)
    metrics=evaluate_contact(tr["ref"],raw)
    if name=="future":
        # This diagnostic emits a block mean. Any entries versus point labels are not estimation accuracy.
        metrics[7:9]=0.
    values=np.r_[metrics,policy_diagnostics(raw,tr["ref"])]
    if not np.isfinite(values).all():raise ValueError("state")
    return (values,raw)if record else values

def phase_trial(seed,i,train):
    family=C_DRIVER[i%(2 if train else 4)]
    profile=C_MATERIALS[(i//(2 if train else 4))%(2 if train else 3)]
    tr=trial(seed,i,family,profile)
    z,j=calibrate(tr)
    return tr,z,j

def phase_condition(tr,seed,i,scene,train=False):
    if scene=="feedback_sensor":return curve(tr,seed,i,scene)
    return perturbation(tr,seed,i,scene,"train"if train else"test")
