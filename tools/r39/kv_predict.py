"""Predict the 44 feedback intervals from pre-cut estimates and a branch-specific virtual trace.
No real post-cut state, force, action or temperature enters these modules.
"""
from kv_learn import *
ROLL=("hybrid","local","flat","nocross","identity")
STEPS_R=1320
RFILES=L_FILES+("kv_predict.py",)
INDS=np.stack([np.r_[3+j,9+j,18+j,24+j,31+j,37+j,43+j]for j in range(6)])
OTHER=np.r_[0:3,15:18,30]
def training_arrays(split,labels=False,pilot=False):
    if labels:
        y=arrays(split,"targets",["trace"],pilot)["trace"]
        return intervals(y[...,100:,:])[...,:43],intervals(y[...,:100,:])[...,:43]
    v=arrays(split,"prefix",["obs","hidden","virtual","hyp"],pilot)
    # Select from hypothetical trajectories using the k=24 decision. Nothing else after k=19.
    return dict(trace=intervals(v["virtual"]),a=v["obs"][:,:,19],h=v["hidden"][:,:,19],g=v["hyp"])
def scale_r(d,y):
    x=d["trace"];err=y-x[...,:43]
    a,b=stats(d["a"]);u,v=stats(d["h"]);p,q=stats(x)
    _,sd=stats(err)
    _,effect=stats(y[:,:,1:]-y[:,:,:1])
    return dict(a=a,b=b,u=u,v=v,p=p,q=q,sd=sd.clip(2.e-4),effect=effect.clip(2.e-4))
def xform(d,s):
    z=d["trace"];count=z.shape[2]
    def expand(v):return np.repeat(v[:,:,None],count,axis=2)
    c=expand(np.concatenate((standard(d["a"],s["a"],s["b"]),standard(d["h"],s["u"],s["v"]),
                np.eye(3,dtype="f")[d["g"].astype(int)]),-1))
    x=standard(z,s["p"],s["q"])
    return x,c,z[...,:43].astype("f")
def project(pred):
    signed=pred[...,:15]
    rms=torch.maximum(pred[...,15:30],signed.abs())
    return torch.cat((signed,rms,pred[...,30:31].clamp_min(0.),torch.maximum(pred[...,31:],rms[...,3:])),dim=-1)
class Forward(nn.Module):
    def __init__(self,key,s):
        super().__init__();self.key=key
        self.register_buffer("sd",torch.from_numpy(s["sd"]))
        self.register_buffer("effect",torch.from_numpy(s["effect"]))
        self.register_buffer("indices",torch.as_tensor(INDS))
        self.register_buffer("eye",torch.eye(6))
        self.start=nn.Sequential(nn.Linear(181,64),nn.SiLU(),nn.Linear(64,64))
        self.trajectory=nn.GRU(49,64,batch_first=True)
        self.joint=nn.Sequential(nn.Linear(10+64+6,40),nn.SiLU(),nn.Linear(40,24))
        self.axis=nn.GRU(7+64,24,batch_first=True)
        self.axis_read=nn.Sequential(nn.Linear(24+64,40),nn.SiLU(),nn.Linear(40,6))
        self.decode=nn.Sequential(nn.Linear(88,64),nn.SiLU(),nn.Linear(64,7))
        self.dense=nn.Sequential(nn.Linear(64,80),nn.SiLU(),nn.Linear(80,43))
    def forward(self,x,c,z):
        dims=x.shape[:-2]
        x=x.reshape(-1,44,49);c=c.reshape(-1,181)
        if self.key=="local":c=torch.cat((c[:,:66],c[:,66:178]*0.,c[:,178:]),-1)
        init=self.start(c)
        h,_=self.trajectory(x,init[None])
        if self.key=="flat":raw=self.dense(h)
        else:
            b=len(c);context=c[:,6:66].reshape(b,6,10)
            adj=self.eye[None].expand(b,-1,-1)
            if self.key!="identity":adj=adj*0.
            seed=self.joint(torch.cat((context,init[:,None,:].expand(-1,6,-1),adj),-1))
            v=x[:,:,self.indices].transpose(1,2)
            hh=h[:,None].expand(-1,6,-1,-1)
            feat=torch.cat((v,hh),-1).reshape(-1,44,71)
            value,_=self.axis(feat,seed.reshape(1,-1,24).contiguous())
            value=value.reshape(b,6,44,24)
            joint=self.axis_read(torch.cat((value,hh),-1)).permute(0,2,3,1)
            common=self.decode(torch.cat((h,value.mean(1)),-1))
            raw=torch.cat((common[:,:,:3],joint[:,:,:2].flatten(-2),common[:,:,3:6],
                           joint[:,:,2:4].flatten(-2),common[:,:,6:],joint[:,:,4:].flatten(-2)),-1)
        return project(z+raw.reshape(*dims,44,43)*self.sd)
    def loss(self,x,c,z,y):
        q=self(x,c,z)
        res=q-y
        peaks=q[...,30:].amax(-2)-y[...,30:].amax(-2)
        loss=rho(res/self.sd).mean()+.20*rho(peaks/self.sd[30:]).mean()
        if self.key!="nocross":
            act=(res[:,:,1:]-res[:,:,:1])/self.effect
            inter=act[:,1]-act[:,0]
            delta=(peaks[:,:,1:]-peaks[:,:,:1])/self.effect[30:]
            loss+=.32*rho(act).mean()+.16*rho(inter).mean()+.18*rho(delta).mean()
        return loss
def fit_r(name,seed,pilot=False):
    setup(seed)
    d=training_arrays("fit",False,pilot)
    y,_=training_arrays("fit",True,pilot)
    s=scale_r(d,y);x=xform(d,s)
    net=Forward(name,s)
    steps=32 if pilot else STEPS_R
    log=optimize(net,(*x,y),steps,7,seed)
    net.cpu().eval()
    v=tensors([q[:1]for q in x],"cpu")
    with torch.no_grad():
        ref=net(*v)
        gap=float(abs(net(*(q[:,:,:1]for q in v))-ref[:,:,:1]).max())
        assert gap<1.e-4
        # A distant virtual feedback suffix cannot revise an earlier output.
        u=v[0].clone();u[...,20:,:]=5.
        assert float(abs(net(u,v[1],v[2])[...,:20,:]-ref[...,:20,:]).max())<1.e-6
    return s,net,log,gap
def load_r(name,seed):
    p=verify(DIR/"kvroll"/nid(name,seed))
    s=dict(np.load(p/"stats.npz"));net=Forward(name,s)
    net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),s
@torch.no_grad()
def infer_r(d,net,s):
    return net(*tensors(xform(d,s),"cpu")).numpy()
