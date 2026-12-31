"""History-only reconstruction at the current decision. No rows after packet 24 are available."""
from mx_yfmeasure import SRC,N,chunks,tag,GROUP,DIR,verify,Task,Path,result,dep,os,sys,json,export,np
from mx_wameasure import source
from kv_learn import nn,torch,stats,standard,setup,optimize,save,tensors
from zt_model import block,put
import time
F=tuple(dict.fromkeys(SRC+("yf_hidden.py","mx_yfmeasure.py","kv_learn.py","zt_model.py",DIR/"yfmeasure/summary/done.json")))
MODES=("smooth","causal","instant","free","no_memory","no_paired","peak_only","no_state","last_step","packets")
SEEDS=(66210,66211,66212)
def sources(k,truth=False):
    a=tuple(DIR/"zsdata"/("p"+source(k,j))/"done.json"for j in range(0,GROUP[k][1],2))
    b=tuple(DIR/"yfmeasure"/tag(t,j)/"done.json"for t,j in chunks()if t==k)
    return a+b if truth else a
def data(k):
    q=[];p=[]
    for j in range(0,GROUP[k][1],2):
        with np.load(verify(DIR/"zsdata"/("p"+source(k,j)))/"legal.npz")as a:
            q.append(a["h"]);p.append(a["past"])
    h=np.concatenate(q);past=np.concatenate(p)
    x=base(h)
    assert abs(x.max(-2)-past).max()<1.e-8
    return h
def labels(k):
    z=[];s=[]
    for t,j in chunks():
        if k!=t:continue
        with np.load(verify(DIR/"yfmeasure"/tag(t,j))/"between.npz")as p:
            s.append(p["samples"]);z.append(p["interval"])
    x=np.concatenate(z)
    return np.stack((np.concatenate(s),x[...,30:43],x[...,np.r_[0,3:15]],x[...,np.r_[15,18:30]]),-2)
def base(h):
    p=h[...,:72].reshape(*h.shape[:-1],6,12)
    return abs(np.concatenate((h[...,77:78],p[...,3],p[...,9]),-1))
def ref(h):
    p=h[...,:72].reshape(*h.shape[:-1],6,12)
    y=np.concatenate((h[...,77:78]-h[...,78:79],p[...,3],p[...,9]),-1)
    return np.stack((base(h),base(h),y,abs(y)),-2)
def features(h):
    # Levels and increments of actually acquired signals. Future commands are not appended.
    p=h[...,:72].reshape(*h.shape[:-1],6,12)
    v=np.concatenate((p[...,0],p[...,3],p[...,5],p[...,8],p[...,9],h[...,72:85]),-1)
    lag=np.diff(v,axis=-2,prepend=v[...,:1,:])
    return np.concatenate((h,lag),-1)
def scale(h,y):
    x=features(h);m,s=stats(x)
    delta=y-ref(h)
    rms=lambda z,d:np.sqrt((z*z).mean(d)).clip(1.e-5).astype("f")
    a=rms(delta,(0,1,2))
    peaks=y[...,1,:].max(-2);raw=base(h).max(-2)
    miss=rms(peaks-raw,(0,1))
    # Additive correction on train only, with no output labels used to center test inputs.
    center=y.mean((0,1,2));center[:,1:7]=0.
    broad=y.std((0,1,2)).clip(1.e-4);broad[:,1:7]=a[:,1:7]
    return dict(mu=m,sd=s,center=center,global_sd=broad,local=a,record=miss,shift=(peaks-raw).mean((0,1)).astype("f"),
        growth=rms(y[...,1,:]-np.abs(y[...,0,:]),(0,1,2)),pair=rms(peaks[:,0]-peaks[:,1],0))
def design(h,s):
    a=features(h);d=standard(a,s["mu"],s["sd"])
    return d,ref(h).astype("f")
class Hidden(nn.Module):
    def __init__(self,kind,s):
        super().__init__();self.kind=kind
        self.first=block(len(s["mu"]),128,96)
        self.read=nn.GRU(96,80,batch_first=True,bidirectional=kind!="causal")
        self.now=block(96,128,160)
        self.last=block(80 if kind=="causal"else 160,112,52)
        for k in ("local","growth","record","pair","center","global_sd"):put(self,k,s[k])
    def forward(self,x,r):
        n,g=x.shape[:2];flat=lambda a:a.flatten(0,1)
        h=flat(x)
        if self.kind=="no_memory":h=torch.cat((h[:,:,:85],h[:,:,85:197]*0.,h[:,:,197:]),-1)
        elif self.kind=="packets":
            p=h[:,:,:72].reshape(n*g,25,6,12)
            h=torch.cat((torch.cat((p[:,:,:,:8],p[:,:,:,8:]*0.),-1).flatten(2),h[:,:,72:76],h[:,:,76:]*0.),-1)
        y=self.first(h)
        hidden=self.now(y)if self.kind=="instant"else self.read(y)[0]
        a=self.last(hidden).reshape(n,g,25,4,13)
        if self.kind=="packets":
            keep=torch.cat((r[:,:,:,:,:1]*0.,r[:,:,:,:,1:7],r[:,:,:,:,7:]*0.),-1)
            v=keep+self.center+a*self.global_sd
        else:v=r+a*self.local
        sensor=v[:,:,:,0].clamp_min(0.)
        mean=v[:,:,:,2]
        ms=torch.maximum(abs(mean),v[:,:,:,3])
        if self.kind=="free":peak=v[:,:,:,1].clamp_min(0.)
        else:
            anchor=sensor
            if self.kind!="no_state":
                anchor=torch.cat((sensor[:,:,:,:1],torch.maximum(sensor[:,:,:,1:],ms[:,:,:,1:])),3)
            peak=anchor+self.growth*nn.functional.softplus(a[:,:,:,1]-1.8)
        if self.kind=="last_step":peak=torch.cat((r[:,:,:-1,1],peak[:,:,-1:]),2)
        return torch.stack((sensor,peak,mean,ms),3)
    def loss(self,x,r,target):
        q=self(x,r);hub=lambda y:torch.sqrt(.04+y.square())-.2
        peak=lambda t:t[:,:,:,1].amax(2)
        e=peak(q)-peak(target)
        cost=hub(e/self.record).mean()+.58*hub((q[:,:,:,1]-target[:,:,:,1])/self.local[1]).mean()
        if self.kind not in ("peak_only","no_state"):
            cost+=.66*hub((q-target)/self.local).mean()
        if self.kind!="no_paired":
            cost+=.19*hub((e[:,0]-e[:,1])/self.pair.clamp(min=2.e-4)).mean()
        return cost
def train(k,j,out=None,steps=1800):
    start=time.perf_counter();setup(j);h=data("fit");y=labels("fit")
    s=scale(h,y);x=design(h,s)
    net=Hidden(k,s);log=optimize(net,(*x,y),steps,24,j)
    assert np.isfinite(log).all()and log[:,0].max()<500.,log[:,0].max()
    net.cpu().eval()
    with torch.no_grad():
        inp=tensors([a[:3]for a in x],"cpu")
        q=net(*inp)
        alt=net(*(a[:,:1].clone()for a in inp));diff=float(abs(q[:,:1]-alt).max())
        swap=[a.clone()for a in inp]
        for a in swap:a[:,:,15:]*=.5
        lead=float(abs(net(*swap)[:,:,:15]-q[:,:,:15]).max())
        if k in ("causal","instant"):assert lead<1.e-6
        assert diff<1.e-4
    state=dict(kind=k,seed=j,n=len(h),steps=steps,begin=float(log[:30,0].mean()),end=float(log[-30:,0].mean()),
       gap=diff,earlier=lead,memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start)
    if out is not None:
        torch.save(net.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"trace.npz",trace=log)
        result(state)
    return state
def name(k,j):return k+str(j)
def load(k,device):
    models=[]
    for j in SEEDS:
        r=verify(DIR/"yffit"/name(k,j))
        s=dict(np.load(r/"spec.npz"));net=Hidden(k,s)
        net.load_state_dict(torch.load(r/"net.pt",map_location="cpu",weights_only=True))
        models.append((net.to(device).eval(),s))
    return models
@torch.no_grad()
def predict(h,models,device="cpu"):
    args=tensors(design(h,models[0][1]),device)
    values=torch.stack([m(*args)for m,s in models])
    return values.mean(0).cpu().numpy()
