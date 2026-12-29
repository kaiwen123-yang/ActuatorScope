"""Full-contact controller calibration under a real one-packet decision delay.
The entire reference at k is committed before the sensor packet at k is read.
"""
from itertools import product
from dx_contactctl import *
from mx_dxtouchctl import get_models
import json
from scipy.stats import t as student

MODELS_S=("static","impulse","ridge","raw_pair","gravity","observer_pair")
FFIELDS=("anticipation","integral","lateral","difference")
SETTINGS=tuple(product((0.,.60,1.20),(.18,.28,.46),(.20,.60),(0.,.22)))
DEFAULT_S=(0.,.28,.20,0.)
SFILES=CLOSE_FILES+("mx_dxtouchctl.py","dx_servo.py",DIR/"dxtouchctl/weights/done.json")
def servo_models():return get_models(verify(DIR/"dxtouchctl/weights"))

class Delayed:
    def __init__(self,tr,z,j,kind,models,param):
        self.kind=kind
        self.g=tr["geo"];self.ref=tr["ref"]
        self.model=None if kind=="static"else Observer(tr,z,j)
        if kind=="ridge":self.read=RidgeTick(models[kind])
        elif kind in LEARN_CTL:self.read=DirectNet(kind,models[kind])
        else:self.read=None
        wt=plant.robot(.3)
        self.pair=(wt,mj.MjData(wt))
        self.mass=.39+.21*z[0]
        self.step=0;self.integral=0.;self.previous_error=0.
        self.last=self.ref["last"].copy();self.committed=self.last.copy()
        a,self.ki,self.lateral,self.diff=param
        t=np.minimum(np.arange(LC)+1.+a,LC-1)
        at=t.astype(int);n=np.minimum(at+1,LC-1)
        self.preview=self.ref["base"][at]+(t-at)[:,None]*(self.ref["base"][n]-self.ref["base"][at])
        self.fallback=False

    def act(self,k,y):
        assert k==self.step
        committed=self.committed.copy()
        r=self.ref
        target=r["request"][k*50]
        state=None
        if self.kind=="static":f,p=static_force(self.g,self.pair,self.mass,y)
        else:
            v=self.model.read(k,y,self.last,self.integral)
            p=v["p"]
            if self.read:
                state,_=self.read.forward(v["x"],v["base"],v["mechanics"][:6],y)
                f=float(state[0])
            else:f=float(v["base"][0])
        err=f-target[3]
        previous=self.integral
        if 10<=k<54:
            inc=self.ki*err+self.diff*(err-self.previous_error)
            self.integral=float(np.clip(.992*previous+np.clip(inc,-.38,.38),-2.8,2.8))
        else:self.integral*=.72
        raw=self.preview[k]+r["axis"][min(k+1,LC-1)]*self.integral
        raw+=self.lateral*(r["map"][:,:2]@(target[:2]-p[:2]))
        self.committed,clip=clip_command(raw,committed,r["q"])
        self.last=committed
        self.previous_error=err
        self.step+=1
        return committed,clip,float(f)

def integrate_servo(tr,z,j,models,method,setting,sub=2,save_all=False):
    ctl=Delayed(tr,z,j,method,models,setting)
    o=tr["sim"];o.restore(tr["initial"]);o.sub=sub
    tape=[];traces=[];flags=[];forces=[]
    for k in range(LC):
        expected=ctl.committed.copy()
        u,clip,estimated=ctl.act(k,o.x[OBS]+tr["noise"][k])
        if not np.array_equal(u,expected):raise ValueError("command modified by current telemetry")
        traces.append(o.step(u,tr["real"][k*50:(k+1)*50]))
        flags.append(clip);tape.append(u);forces.append(estimated)
    record=(np.vstack(traces),np.asarray(forces),np.r_[False,flags[:-1]],np.zeros(LC),np.stack(tape))
    y=evaluate_contact(tr["ref"],record)
    return (y,record)if save_all else y

def preference(y):
    # Absolute performance index in N-equivalent development units, not a replacement for joint acceptance.
    return (y[...,0]+.65*y[...,1]+.035*y[...,2]+.035*y[...,3]+.20*np.maximum(y[...,4]-2.12,0.)+
            .50*y[...,5]+.75*y[...,6]+.50*y[...,11])

def common_task(seed,i,kind,materials,shared=None):
    if shared is None:shared=common(seed,i,0)
    frames=[trial(seed,i,kind,m,shared=shared)for m in materials]
    z,j=calibrate(frames[0])
    return frames,z,j

def stratified(y):
    i=np.arange(len(y))
    for k,label in enumerate(("same","drive","surface","both")):
        x=y[(i%4>=2)==bool(k%2)]
        yield label,(x[:,2:3]if k>=2 else x[:,:2])
    for j,m in enumerate(C_MATERIALS):yield m,y[:,j:j+1]
    for j,f in enumerate(C_DRIVER):yield f,y[i%4==j]
    yield "all",y

def comparison(v,keys,ref):
    rows=[]
    for group,x in stratified(v):
        for j,name in enumerate(keys):
            a=x[:,:,:,j];b=x[:,:,:,keys.index(ref)]
            counters=joint_contact(a,b)
            ok={k:int(t.any(2).sum())if k in ("burden","over5")else int(t.all(2).sum())for k,t in counters.items()}
            primary={k0:float(value)for k0,value in zip(NAMES_C,a.mean((0,1,2))[:16])}
            rows.append(dict(group=group,method=name,baseline=ref,n=len(a),conditions=int(a.shape[0]*a.shape[1]),
                      **ok,**primary,utility=preference(a).mean(),max_release=a[...,5].max(),worst_peak=a[...,4].max(),
                      worst_I=(a[...,28:34]-b[...,28:34]).max(),worst_shaft=(a[...,34:40]-b[...,34:40]).max()))
    return rows
