"""Per-packet numerical attention inference, caching only past and current keys and values."""
from dx_duocpu import *
CACHE_FILES=COMPACT_D+("dx_cache.py","mx_dxattention.py","dx_altfit.py",DIR/"dxattention/summary/done.json")
class CachedReadout:
    def __init__(self,kind,W):
        assert kind in ("gate_features","plain","filter")
        self.kind=kind;self.w=W
        self.at=0
        self.cache=np.zeros((2,2,4,LC,16),dtype="f")
    def mat(self,stem,x):
        return self.w[stem+".weight"]@x+self.w[stem+".bias"]
    def norm(self,stem,x):
        y=x-x.mean()
        return y/np.sqrt(np.mean(y*y)+np.float32(1.e-5))*self.w[stem+".weight"]+self.w[stem+".bias"]
    def block(self,j,x):
        prefix="memory.path."+str(j+1)+"."
        q,k,v=self.mat(prefix+"qkv",self.norm(prefix+"norm",x)).reshape(3,4,16)
        cs=self.w[prefix+"cs"][self.at];sn=self.w[prefix+"sn"][self.at]
        def rotate(y):
            out=np.empty_like(y)
            out[:,0::2]=cs*y[:,0::2]-sn*y[:,1::2]
            out[:,1::2]=sn*y[:,0::2]+cs*y[:,1::2]
            return out
        end=self.at+1
        self.cache[j,0,:,self.at]=rotate(k)
        self.cache[j,1,:,self.at]=v
        keys=self.cache[j,0,:,:end];values=self.cache[j,1,:,:end]
        score=np.sum(keys*rotate(q)[:,None],axis=-1)*.25
        w=np.exp(score-score.max(1,keepdims=True))
        w/=w.sum(1,keepdims=True)
        mixed=np.sum(values*w[:,:,None],axis=1).reshape(-1)
        y=x+self.mat(prefix+"mix",mixed)
        u=self.norm(prefix+"ff.0",y)
        return y+self.mat(prefix+"ff.3",swish(self.mat(prefix+"ff.1",u)))
    def forward(self,obs):
        d={k:t.astype("f",copy=False)for k,t in obs.items()}
        w=self.w;cur=d["signal"];u=d["x"]*w["mask"]
        assert self.at<LC
        extra=d["split"]if self.kind=="gate_features"else np.zeros_like(d["split"])
        seq=np.concatenate((u,.25*d["tare"],.25*cur,extra))
        h=self.mat("memory.path.0",swish(self.mat("encoder.0",seq)))
        h=self.block(1,self.block(0,h))
        self.at+=1
        h=self.mat("memory.path.4",self.norm("memory.path.3",h))
        raw=self.mat("readout.2",swish(self.mat("readout.0",h)))
        theta=2.65*np.tanh(raw[14:21]/2.65)
        if self.kind=="plain":
            anchor=np.concatenate((np.zeros(2,dtype="f"),.16*u[24:30],cur*w["kt"]))
        else:anchor=d["prior"]
        state=anchor+2.*w["sx"]*raw[:14]
        now=np.concatenate((np.array([state[0],0.,state[0],0.],dtype="f"),abs(cur),abs(state[8:14])))
        level=d["forecast"]if self.kind=="gate_features"else now[None]
        info=((level-now)/w["sr"]).clip(-8.,8.)if self.kind=="gate_features"else np.zeros((4,16),dtype="f")
        motion=np.concatenate((state[:2]/2.,state[2:8]/.1,(state[8:14]-d["tare"]*w["kt"])/.4))
        query=np.concatenate((h,d["act"],theta,motion.clip(-10.,10.),info.ravel()))
        h0=swish(self.mat("actions.0",query))
        y=self.mat("actions.4",swish(self.mat("actions.2",h0)))
        if self.kind=="gate_features":
            g=np.repeat(sigmoid(y[64:]+1.7),[3,1,6,6])
            level=now+g*(level-now)
        q=y[:64].reshape(4,16)
        v=q[:2]*w["sr"]*1.5
        forecast=level+np.vstack((v,v[1]+2.*w["se"]*q[2:]))
        return state,forecast,theta

def cache_models(folder):
    return {name:dict(np.load(folder/f"{name}.npz"))for name in ("plain","filter","gate_features")}
