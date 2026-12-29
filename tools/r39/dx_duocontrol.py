"""Four uses of one causal state: innovation feedback, one-step preview, action score and retargeting.
The editable reference is always for the next packet; the current packet is already committed.
"""
from dx_duocpu import *

HFILES=COMPACT_D+("mx_dxduocpu.py","dx_duocontrol.py",DIR/"dxduocpu/weights/done.json")
BASE_GAINS=(1.2,.46,.60,0.)
MID_GAINS=(.90,.36,.34,.09)
CHOICES=(("static","static"),*((k,"feedback")for k in
         ("physical","local","ridge","ridge_split","plain","bias","filter","roll","features",
          "gate_features","gate_pair","gate_linked","gate_free")),
         *((k,"action")for k in ("physical","ridge_split","plain","filter","roll","gate_roll","gate_features",
                            "gate_pair","gate_linked","gate_free")),
         ("physical","preview"),("gate_linked","preview"),("gate_linked","guard"),
         ("physical","slope"),("gate_linked","slope"),
         ("local","scale"),("latent","scale"),("gate_linked","scale"))
METHOD_NAMES=tuple(k+"__"+mode for k,mode in CHOICES)
def extra_bias(est,ref,k,mode):
    d=est[1:]
    req=ref["request"][(k+1)*50:(k+2)*50,3].mean()
    if k<7 or k>53:return 0.,0
    if mode=="slope":
        # Approximate pressure gradient w.r.t. the effective normal reference offset.
        b=(d[2,0]-d[1,0])/.70
        v=-b*(d[0,0]-req)/(.055+b*b)
        adj=float(np.clip(v,-.35,.35))
        return adj,int(abs(adj)>1.e-7)
    score0=np.maximum(0.,d[:,1])+.045*np.maximum(0.,d[:,3])+.20*np.maximum(0.,d[:,2]-max(.15,req)-.12)
    if mode=="guard":
        ok=(d[:,4:]<=d[:1,4:]+DRY).all(1)&(d[:,2]<=d[0,2]+DRY)
        score0=np.where(ok,score0,np.inf)
    key=int(score0.argmin())
    return float(BIAS_D[key]),key

def gravity_tape(alt,z):
    geo=alt.g;ref=alt.ref
    gains=plant.KP*(1.+.18*z[1:7])
    assert gains.min()>0.
    plan=[]
    for k,q in enumerate(ref["qr"]):
        _,g,_,J,_=geo.terms(q)
        wt=plant.terms(*alt.pair,q,np.zeros(6))[1]
        gravity=g+(wt-g)*(alt.mass/.3)
        torque=gravity-J[2]*ref["request"][50*k,3]
        plan.append((torque-geo.g0)/gains)
    return np.stack(plan)

class ControlD:
    def __init__(self,view,z,j,models,method,param):
        self.kind,self.mode=method
        self.alt=Delayed(view,z,j,"static",None,param)
        self.model=SplitObserver(view,z,j)if self.kind!="static"else None
        self.core=Predictor(self.kind,models)if self.model else None
        self.displaced=0.
        self.offsets=gravity_tape(self.alt,z)if self.mode=="scale"else None
        self.recent=0.
    def update(self,k,y):
        alt=self.alt;ref=alt.ref
        cmd=alt.committed.copy()
        if self.mode=="static"or k==LC-1:
            issued,flag,force=alt.act(k,y)
            if k==LC-1 and self.model is not None:
                # No further decision. Preserve state accuracy on this last sample too.
                # The previous command is saved by the caller in self.past.
                v=self.model.read(k,y,self.past,self.saved_integral)
                xx=v["x"].copy();xx[list(MASKED)]=0.
                row=dict(x=xx,signal=y[6:],tare=ref["amp0"],prior=v["base"][:14],static=v["mechanics"][3:4],
                         split=v["split"],aux=v["aux"],act=np.zeros(34),forecast=np.zeros((4,16)))
                force=float(self.core.forward(row)[0][0])
            return issued,flag,force,0
        old=alt.integral;prev=alt.previous_error
        obs,u,options,flag=causal_packet(self.model,alt,k,y)
        state,forecast,theta=self.core.forward(obs)
        if not np.isfinite(state).all()or not np.isfinite(forecast).all()or not np.isfinite(theta).all():
            raise ArithmeticError("nonfinite prediction")
        measured=float(state[0])
        nominal=alt.committed.copy()
        self.past=u.copy()
        if self.mode in ("action","guard","slope"):
            offset,chosen=extra_bias(forecast,ref,k,self.mode)
            candidate,cut=clip_command(nominal+ref["axis"][k+1]*offset,u,ref["q"])
            if self.mode!="slope":np.testing.assert_array_equal(candidate,options[chosen])
            # Count a limiter if either the base request or its modification reached a limit.
            alt.committed=candidate;flag=bool(flag or cut)
        elif self.mode in ("feedback","preview","scale"):
            target=ref["request"][50*k]
            err=measured-target[3]
            if self.mode=="preview":err=float(forecast[0,0]-ref["request"][k*50:(k+1)*50,3].mean())
            if 10<=k<54:
                increment=alt.ki*err+alt.diff*(err-prev)
                alt.integral=float(np.clip(.992*old+np.clip(increment,-.38,.38),-2.8,2.8))
            else:alt.integral=.72*old
            alt.previous_error=err
            p=alt.g.terms(y[:6])[-1]
            raw=alt.preview[k]+ref["axis"][k+1]*alt.integral+alt.lateral*(ref["map"][:,:2]@(target[:2]-p[:2]))
            if self.mode=="scale":
                delta=.22*float(theta[0])
                self.recent=.50*self.recent+.50*np.clip(delta,-.50,.50)
                g=1.+.70*np.sign(self.recent)*max(abs(self.recent)-.055,0.)
                raw+=np.clip((1./g-1.)*self.offsets[k+1],-.018,.018)
            alt.committed,flag=clip_command(raw,u,ref["q"])
        else:raise KeyError(self.mode)
        self.saved_integral=alt.integral
        if not np.array_equal(cmd,u):raise RuntimeError("commit mismatch")
        changed=int(abs(alt.committed-nominal).max()>1.e-8)
        return u,flag,measured,changed

def test_loop_d(tr,z,j,models,method,settings,c,sub=2,record=False):
    ctl=ControlD(permitted(tr),z,j,models,method,settings)
    w=World(tr,c,sub)
    trace=[];force=[];flags=[];sent=[];changed=[]
    try:
        for k in range(LC):
            next_u=ctl.alt.committed.copy()
            y=w.sensed(k)
            u,clip,estimated,move=ctl.update(k,y)
            if not np.array_equal(next_u,u):raise ValueError("late substitution")
            trace.append(w.advance(k,u))
            sent.append(u);flags.append(clip);force.append(estimated);changed.append(move)
    finally:w.reset_parameters()
    wire=np.stack(sent)
    assert abs(np.diff(wire,axis=0)).max()<.02500001
    assert abs(wire-tr["ref"]["q"]).max()<.12000001
    data=(np.vstack(trace),np.asarray(force),np.r_[False,flags[:-1]],np.array(changed),wire)
    value=evaluate_contact(tr["ref"],data)
    if record:return value,data
    return value
