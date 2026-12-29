"""Controlled A/B/C experiment with no hidden identity available before or after the information action."""
import copy
from dx_crossread import *
from dx_duocontrol import *
ABCFILES=HFILES+("dx_crossread.py","mx_dxcross.py","mx_dxcviews.py","dx_crossfit.py",
       "mx_dxcfit.py","mx_dxcscore.py","dx_jointpulse.py",DIR/"dxcscore/summary/done.json")
PREP_K=16
UPDATE_K=PREP_K+2
BEGIN_K=UPDATE_K+1
STAGES=("unchanged","before","after")
CORE_B=("physical","gate_features")
GRID_MAIN=tuple((p,b,c,g)for g in (False,True)for p in ("natural","directed")
                for b in CORE_B for c in ("direct","paired"))
GRID_EXTRA=(("natural","gate_features","delta",False),("directed","gate_features","delta",False),
            ("natural","physical","delta",False),("directed","physical","delta",False),
            ("natural","gate_linked","direct",False),("natural","gate_linked","paired",False),
            ("directed","gate_linked","paired",False),("forced","gate_features","paired",False),
            ("muted","gate_features","paired",False),("mirror","gate_features","paired",False),
            ("forced","physical","paired",False),("muted","physical","paired",False),
            ("cautious","gate_features","paired",False),("withdraw","gate_features","paired",False))
GRID_ABC=(("natural","physical","none",False),)+GRID_MAIN+GRID_EXTRA

def convert_key(t):
    return "_".join((t[0],t[1],t[2],"guarded"if t[3]else"open"))
KEYS_ABC=tuple(convert_key(x)for x in GRID_ABC)

def apply_stage(tr,seed,i,stage):
    # The two interventions share the same magnitudes and time profile relative to the onset.
    m=("servo","torque","meter","mixture")[(i//12)%4]
    if stage=="unchanged":return perturbation(tr,seed,i,"steady","test")
    r=perturbation(tr,seed,i,m,"test")
    onset=9 if stage=="before"else 28
    a=np.arange(LC)
    idx=(a-onset+r["start"]).clip(0,LC-1)
    for k in ("kp","kt","meter"):r[k]=r[k][idx]
    env=r["env"].copy()
    r["env"][:MSEC]=env[np.repeat(idx,50)*50+np.tile(np.arange(50),LC)]
    r["env"][-1]=r["env"][-2]
    r["start"]=onset
    return r

def information(model,obs,u,options):
    # Replay a nominal surface; one gain variation at a time. No true gain, switch timing or response.
    o=model.filter.obs.device;ref=model.ref
    snapshot=o.state()
    k=PREP_K
    J=model.filter.geo.terms(o.x[12:18])[3]
    est=obs["prior"][0];speed=J[2]@o.x[18:24]
    pos=model.filter.geo.terms(o.x[12:18])[-1][2]
    plane=pos+max(0.,est+8.*speed)/900. if est>.075 else ref["nominal"]
    goal=ref["request"][50*(k+1):50*(k+2)]
    records=[];res=[]
    try:
        for gain,external in ((1.,0.),(.78,0.),(1.22,0.),(1.,.20)):
            o.restore(snapshot)
            e=env_for(1,50,plane,900.,8.)
            e[:,14]=gain
            o.step(u,e);middle=o.state()
            e[:,1]=-external
            data=[];hits=[]
            for cmd in options:
                o.restore(middle)
                samples=o.step(cmd,e)
                data.append(o.x[OBS].copy())
                hits.append(segment(samples,goal))
            records.append(data);res.append(hits)
    finally:o.restore(snapshot)
    packet=np.array(records)
    values=np.array(res)
    scale=model.filter.weights
    direction=(packet[2]-packet[1])/(2.*scale)
    pressure=(packet[3]-packet[0])/(.20*scale)
    raw=np.sum(direction*direction,1)
    info=np.maximum(0.,raw-np.sum(direction*pressure,1)**2/(1.+np.sum(pressure*pressure,1)))
    cap=max(.15,float(goal[:,3].mean()))+.12
    cost=values[:3,:,1]+.045*values[:3,:,3]+.20*np.maximum(0.,values[:3,:,2]-cap)
    # The chosen probe must offer information beyond the no-probe action. A tie stays natural.
    extra=np.maximum(0.,cost-cost[:,:1]).max(0)
    utility=np.log1p(info)-extra/.060
    disagree=bool(np.ptp(cost.argmin(1))>0)
    risk=np.max(values[:3,:,4:10]*plant.KT/plant.CAP,axis=(0,2))
    ok=risk<.85
    opt=int(np.argmax(np.where(ok,utility,-np.inf)))
    cautious=opt if (disagree and ok[opt]and utility[opt]>utility[0]+1.e-8)else 0
    # Primary active policy checks decision relevance and improved discrimination.
    # Charge the entire episode for the pulse. The cost-screened ablation is kept separately.
    best=int(np.argmax(np.where(ok,info,-np.inf)))
    selected=best if (disagree and ok[best] and info[best]>info[0]+1.e-8)else 0
    forced=int(1+np.argmax(info[1:]))
    return dict(selected=selected,cautious=cautious,forced=forced,disagree=disagree,info=info,forecast=packet[0],
                extra=extra,risk=risk,utility=utility)
def perturb_key(p,h):
    if p=="natural":return 0
    if p in ("directed","withdraw"):return h["selected"]
    if p=="cautious":return h["cautious"]
    if p=="mirror":return 3-h["forced"]
    if p in ("forced","muted"):return h["forced"]
    raise KeyError(p)

class ABC:
    def __init__(self,view,z,j,models,heads,option,settings=BASE_GAINS):
        self.policy,self.kind,self.variant,self.guarded=option
        self.alpha=Delayed(view,z,j,"static",None,settings)
        self.observer=SplitObserver(view,z,j)
        self.core=Predictor(self.kind,models)
        if self.variant!="none":
            self.critic=ContrastCPU(self.variant,heads.get((self.kind,self.variant)))
        self.pack=None;self.replacement=None
    def apply(self,k,y):
        control=self.alpha
        if k==LC-1:
            last=control.last;integral=control.integral
            v,flag,_=control.act(k,y)
            r=self.observer.read(k,y,last,integral)
            xx=r["x"].copy();xx[list(MASKED)]=0.
            x=dict(x=xx,prior=r["base"][:14],static=r["mechanics"][3:4],signal=y[6:],
                   tare=control.ref["amp0"],split=r["split"],aux=r["aux"],
                   act=np.zeros(34),forecast=np.zeros((4,16)))
            force=float(self.core.forward(x)[0][0])
            return v,flag,force,0
        if (self.policy=="muted"or (self.policy=="withdraw"and self.pack is not None and self.pack["selected"]))and k==UPDATE_K:
            # The low-level loop always receives the actual packet. Only the upper model ignores it once.
            copy0=copy.copy(control)
            record,_,_,_=causal_packet(self.observer,copy0,k,self.replacement)
            state,_,_=self.core.forward(record)
            v,flag,_=control.act(k,y)
            return v,flag,float(state[0]),0
        x,v,actions,flag=causal_packet(self.observer,control,k,y)
        state,branch,theta=self.core.forward(x)
        if not np.isfinite(branch).all():raise ArithmeticError("branch")
        key=0
        if k==PREP_K:
            self.pack=information(self.observer,x,v,actions)
            key=perturb_key(self.policy,self.pack)
            self.replacement=self.pack["forecast"][key].copy()
        if BEGIN_K<=k<=53 and self.variant!="none":
            delta=self.critic.read(x,state,branch)
            key=choose_change(delta,self.guarded)
        if key:
            actual,lim=clip_command(control.committed+control.ref["axis"][k+1]*BIAS_D[key],v,control.ref["q"])
            if not np.array_equal(actual,actions[key]):raise RuntimeError("candidate")
            control.committed=actual;flag=flag or lim
        return v,bool(flag),float(state[0]),key

def abc_episode(tr,z,j,worlds,heads,method,c,sub,trace=False):
    agent=ABC(permitted(tr),z,j,worlds,heads,method)
    w=World(tr,c,sub)
    records=[];sent=[];estimated=[];flags=[];codes=[]
    try:
        for k in range(LC):
            current=agent.alpha.committed.copy()
            y=w.sensed(k)
            u,flag,pressure,a=agent.apply(k,y)
            if not np.array_equal(u,current):raise RuntimeError("one-step advance")
            records.append(w.advance(k,u));sent.append(u)
            estimated.append(pressure);flags.append(flag);codes.append(a)
    finally:w.reset_parameters()
    data=(np.vstack(records),np.array(estimated),np.r_[False,flags[:-1]],np.array(codes),np.stack(sent))
    assert abs(np.diff(data[-1],axis=0)).max()<.02500001
    summary=evaluate_contact(tr["ref"],data)
    q=agent.pack
    code=codes[PREP_K];deployed=np.array(codes)[BEGIN_K:54]
    info=np.r_[code,q["selected"],q["forced"],q["disagree"],q["info"],q["extra"],q["risk"],q["utility"],
        np.sum(deployed!=0),estimated[UPDATE_K]-data[0][50*UPDATE_K,50],
        np.linalg.norm(data[0][50*UPDATE_K,OBS]-agent.replacement)]
    return (summary,info,data)if trace else (summary,info)
