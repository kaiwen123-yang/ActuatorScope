"""No batch, teacher signal, or autograd step during actual controller execution."""
from dx_duet import *
import json
from scipy.stats import t as student
READERS=("physical","local","ridge","ridge_split","plain","bias","filter","roll","features",
          "latent","project","interaction","linked","linked_free","gate_roll","gate_features",
          "gate_pair","gate_linked","gate_free")
COMPACT_D=DUO_FILES+("dx_duocpu.py","mx_dxduet.py","dx_duonet.py","mx_dxduofit.py","dx_duoscore.py",
       "mx_dxduoscore.py","dx_balance.py","dx_touchlearn.py","mx_dxtouch.py",DIR/"dxduoscore/summary/done.json")

def load_cpu(folder):
    names=json.loads((folder/"result.json").read_text())["readers"]
    return {k:dict(np.load(folder/f"{k}.npz"))for k in names if k not in ("local","physical")}

class Predictor:
    def __init__(self,kind,models):
        self.k=kind
        self.h=np.zeros(112,dtype="f")
        self.w=models.get(kind)
        self.prev=self.lag=None
    def layer(self,name,x):
        return self.w[name+".weight"]@x+self.w[name+".bias"]
    def linear(self,d):
        f=self.w
        vec=[d["x"],d["static"]*.5,d["signal"]*.25,d["tare"]*.25]
        if self.k=="ridge_split":vec.extend((d["split"],d["aux"].clip(-6.,6.)))
        r=np.concatenate(vec)
        if self.prev is None:self.prev=self.lag=r
        z=np.concatenate(([1.],r,self.prev,self.lag))
        self.lag,self.prev=self.prev,r
        a=np.concatenate((z,d["act"],(d["forecast"]/f["scale"]).clip(-200.,200.).ravel()))
        return d["prior"]+z@f["state"],d["forecast"]+(a@f["action"]).reshape(4,16),np.zeros(7)

    def forward(self,obs):
        k=self.k
        if k in ("physical","local"):
            v=obs["prior"].copy()
            if k=="local":v[:2]=obs["aux"][23],obs["aux"][22:24].mean()
            return v,obs["forecast"],obs["aux"][24:]if k=="local"else np.zeros(7)
        if k in ("ridge","ridge_split"):return self.linear(obs)
        d={k0:t.astype("f",copy=False)for k0,t in obs.items()}
        w=self.w;cur=d["signal"]
        u=d["x"]*w["mask"]
        code=w["switch"]
        angles=d["split"]if code[0]else np.zeros_like(d["split"])
        x=np.concatenate((u,.25*d["tare"],.25*cur,angles))
        feature=swish(self.layer("encoder.0",x))
        q=w["memory.weight_ih_l0"]@feature+w["memory.bias_ih_l0"]
        prev=w["memory.weight_hh_l0"]@self.h+w["memory.bias_hh_l0"]
        reset=sigmoid(q[:112]+prev[:112]);update=sigmoid(q[112:224]+prev[112:224])
        h=self.h=update*self.h+(1.-update)*np.tanh(q[224:]+reset*prev[224:])
        raw=self.layer("readout.2",swish(self.layer("readout.0",h)))
        theta=2.65*np.tanh(raw[14:21]/2.65)
        if k in ("plain","bias"):
            f0=d["static"]if k=="bias"else np.zeros(1,dtype="f")
            anchor=np.concatenate((f0,f0,.16*u[24:30],cur*w["kt"]))
        elif code[1]:
            a=d["aux"]
            f=(a[:2]-a[2:16].reshape(2,7)@theta).clip(0.,9.)
            static=(d["static"]+a[16:22]@theta[1:]).clip(0.,9.)
            gate=sigmoid(raw[21:22])
            end=f[1:]+gate*(static-f[1:])
            anchor=np.concatenate((end,np.array([f.mean()],dtype="f"),d["prior"][2:]))
        else:anchor=d["prior"]
        v=anchor+2.*w["sx"]*raw[:14]
        now=np.concatenate((np.asarray([v[0],0.,v[0],0.],dtype="f"),abs(cur),abs(v[8:14])))
        if code[2]:
            prior=d["forecast"]
            info=((prior-now)/w["sr"]).clip(-8.,8.)
        else:
            prior=now[None,:]
            info=np.zeros((4,16),dtype="f")
        b=np.concatenate((v[:2]/2.,v[2:8]/.1,(v[8:14]-d["tare"]*w["kt"])/.4))
        a=np.concatenate((h,d["act"],theta,b.clip(-10.,10.),info.ravel()))
        z=self.layer("actions.4",swish(self.layer("actions.2",swish(self.layer("actions.0",a)))))
        if code[3]:prior=now+np.repeat(sigmoid(z[64:]+1.7),[3,1,6,6])*(prior-now)
        y=z[:64].reshape(4,16)
        level=y[:2]*w["sr"]*1.5
        response=prior+np.vstack([level,level[1]+y[2:]*w["se"]*2.])
        return v,response,theta
