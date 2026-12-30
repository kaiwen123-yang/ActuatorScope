"""Common evolution and causal action contrasts. Every candidate refers to slot zero.
The real controlled trace and true hardware response are training or scoring targets only.
"""
from kv_predict import RFILES,arrays,intervals,torch,nn,np,stats,standard,project,rho,optimize,setup,tensors,save
from mx_flow import DIR,verify
from mx_kvpeak import read_peak
from scipy.stats import t as student
from base39 import export
import json
SEEDS=(44101,44102,44103)
VERSIONS=("independent","twin","split","signed")
FILES=RFILES+("lh_delta.py","mx_kvpeak.py","mx_kvroll.py",DIR/"kvpeak/summary/done.json")
FIELDS=np.r_[0:4,16:40,4]
CELLS={"force":slice(0,2),"xy":slice(2,4),"rms_A":slice(4,10),"rms_Nm":slice(10,16),
       "peak_A":slice(16,22),"peak_Nm":slice(22,28),"peak_N":slice(28,29)}
EPS=1.e-7
def frame(a,h,g,peak,history,virtual):
    return dict(trajectory=virtual,c=np.concatenate((a,h,np.eye(3)[np.asarray(g,dtype=int)]),-1),peak=peak,rms=history)
def kv(part,label=False,pilot=False):
    if label:
        r=arrays(part,"targets",["trace","metrics"],pilot)
        z=intervals(r["trace"])[...,20:,:43]
        y=r["metrics"][...,FIELDS]
        return z,y
    q=arrays(part,"prefix",["obs","hidden","virtual","hyp"],pilot)
    v=q["obs"][...,:20,:]
    j=v[...,6:].reshape(*v.shape[:-1],6,10)
    current=np.concatenate([j[...,0],j[...,3]],-1)
    peak=abs(np.concatenate((current,v[...,:1]),-1)).max(-2)
    prior=np.concatenate([np.zeros((*current.shape[:-2],2)),(current**2).mean(-2)],-1)
    return frame(q["obs"][...,24,:],q["hidden"][...,24,:],q["hyp"],peak,prior,intervals(q["virtual"]))
def diff(a):return a[...,1:,:,:]-a[...,:1,:,:]
def delta(a):return a[...,1:,:]-a[...,:1,:]
def scale(d,z,y):
    v=d["trajectory"]
    a,b=stats(d["c"]);mu,sd=stats(v);_,dx=stats(diff(v));_,s=stats(z-v[...,:43])
    _,dz=stats(diff(z));_,dy=stats(delta(y))
    return dict(a=a,b=b,mu=mu,sd=sd,x=dx.clip(2.e-6),level=s.clip(1.e-5),z=dz.clip(1.e-5),y=dy.clip(2.e-6))
def prep(d,s):
    t=d["trajectory"].astype(float)
    dx=((t-t[...,:1,:,:])/s["x"]).clip(-10.,10.)
    return tuple(z.astype("f")for z in (standard(t,s["mu"],s["sd"]),dx,standard(d["c"],s["a"],s["b"]),
                  t[...,:43],d["peak"],d["rms"]))
def summary_of(z,past,pre):
    sq=z[...,15:30].square()
    rms=sq.sum(-2)
    full=torch.cat((rms[...,:1],rms[...,1:3].sum(-1,keepdim=True),rms[...,3:]),-1)
    full=((full+20.*pre.unsqueeze(-2))/64.).clamp_min(1.e-14).sqrt()
    x=sq[...,:26,:].mean(-2)
    slide=torch.cat((x[...,:1],x[...,1:3].sum(-1,keepdim=True)),-1).clamp_min(1.e-14).sqrt()
    pk=torch.cat((z[...,31:43],z[...,30:31]),-1).amax(-2)
    pk=torch.maximum(pk,past.unsqueeze(-2))
    return torch.cat((full[...,:1],slide[...,:1],full[...,1:2],slide[...,1:2],full[...,2:],pk),-1)
class DeltaNet(nn.Module):
    def __init__(self,key,s):
        super().__init__();self.key=key
        self.initial=nn.Sequential(nn.Linear(181,72),nn.SiLU(),nn.Linear(72,64))
        self.core=nn.GRU(49,64,batch_first=True)
        self.state=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,43))
        self.response=nn.GRU(113,48,batch_first=True)
        self.effect=nn.Sequential(nn.Linear(112,72),nn.SiLU(),nn.Linear(72,43))
        self.correct=nn.Sequential(nn.Linear(29+29+64+48,72),nn.SiLU(),nn.Linear(72,29))
        for k in ("z","level","y"):self.register_buffer(k,torch.as_tensor(s[k],dtype=torch.float32))
    def forward(self,x,d,c,v,peak,rms):
        # Never pool across the candidate axis. Only the unedited branch may be reused.
        n,r=x.shape[:2]
        h=self.initial(c)
        separate=self.key in ("split","signed")
        inp=x[:,:1]if separate else x
        m=inp.shape[1]
        history,_=self.core(inp.flatten(0,1),h[:,None].expand(-1,m,-1).reshape(1,-1,64).contiguous())
        common=history.reshape(n,m,44,64).expand(-1,r,-1,-1)
        u=d if self.key!="independent"else x
        react,_=self.response(torch.cat((common,u),-1).flatten(0,1))
        react=react.reshape(n,r,44,48)
        extra=self.effect(torch.cat((common,react),-1))
        base=self.state(common)
        if separate:extra=extra-extra[:,:1]
        z=project(v+self.level*base+self.z*extra)
        vals=summary_of(z,peak,rms)
        mech=summary_of(v,peak,rms)
        rel=lambda a:a-a[:,:1]
        g0=rel(mech)/self.y
        g=rel(vals)/self.y
        more=self.correct(torch.cat([g0.clamp(-8.,8.),g.clamp(-8.,8.),common[:,:,-1],react[:,:,-1]],-1))
        # Score head estimates a paired residual. independent receives absolute trajectories only.
        forecast=g+(rel(more)if self.key!="independent"else 0.*more)
        return z,forecast*self.y
    def loss(self,x,d,c,v,peak,rms,z,y):
        # Batch x mechanism x action. Never treat the same parent's actions as independent observations.
        b,m,r=x.shape[:3]
        pred,g=self(*(t.flatten(0,1)for t in (x,d,c,v,peak,rms)))
        e=pred.reshape_as(z)-z
        a=(e[:,:,1:]-e[:,:,:1])/self.z
        target=(y[:,:,1:]-y[:,:,:1])/self.y
        hat=g.reshape_as(y)[:,:,1:]/self.y
        err=hat-target
        loss=.45*rho(e[...,5:,:]/self.level).mean()+.35*rho(a[...,5:,:]).mean()+.65*rho(err).mean()
        if m==2:loss+=.13*rho(err[:,1]-err[:,0]).mean()
        if self.key=="signed":
            label=target[...,4:28];read=hat[...,4:28]
            sign=torch.sign(label)
            mask=(label.abs()*self.y[4:28]>EPS).to(read)
            weight=(.50+.50*label.abs().clamp_max(2.))*mask
            loss+=.19*(weight*nn.functional.softplus(-sign*read*5.)).mean()
        return loss
def score_model(d,net,s):
    with torch.no_grad():
        q=prep(d,s);shape=q[0].shape[:-3]
        v=tensors([a.reshape(-1,*a.shape[len(shape):])for a in q],"cpu")
        z,g=net(*v)
        return z.numpy().reshape(*shape,*z.shape[1:]),g.numpy().reshape(*shape,*g.shape[1:])
def train_delta(key,seed,d,z,y,steps,batch=7):
    setup(seed)
    s=scale(d,z,y);net=DeltaNet(key,s)
    x=prep(d,s)
    # Store the paired difference before casting to float for small peak shifts.
    diffy=y-y[...,:1,:]
    log=optimize(net,(*x,z,diffy),steps,batch,seed)
    net.cpu().eval()
    check={k:v[:1].copy()for k,v in d.items()}
    a,b=score_model(check,net,s)
    check["trajectory"][...,1,:,:]=check["trajectory"][...,0,:,:]
    q,g=score_model(check,net,s)
    assert np.max(abs(g[...,0,:]))<1.e-7
    gap=float(abs(g[...,1,:]).max())
    unchanged=float(abs(g[...,2:,:]-b[...,2:,:]).max())
    assert gap<1.e-5 and unchanged<1.e-5
    return net,s,log,gap,unchanged
def load_model(folder,key,seed):
    p=verify(DIR/folder/f"{key}_{seed}")
    s=dict(np.load(p/"stats.npz"));net=DeltaNet(key,s)
    net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
    return net.eval(),s
