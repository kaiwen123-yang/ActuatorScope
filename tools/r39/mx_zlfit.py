"""Linearized intervention head conditioned on a nonlinear shared posterior trajectory.
The nominal branch gets the drift. Other branches are updated only by their own perturbation.
"""
from mx_zldata import GROUPS,batches,ZLFILES
from mx_flow import Task,DIR,result,dep,verify
from kv_learn import setup,stats,standard,nn,torch,optimize,tensors,save
from kv_predict import project
from qx_stats import receipt
from pathlib import Path
import os,sys,numpy as np,time
MODES=("tangent","nodual","noenergy","pooled","gru","uncentered")
SEEDS=(49101,49102,49103)
STEPS=3000
N=39
FL=ZLFILES+("mx_zlfit.py","kv_learn.py","kv_predict.py","qx_stats.py")
def label(k,s):return k+str(s)
def read(part,pilot=False,teacher=False):
    where="labels"if teacher else "legal";rows=[]
    for k in batches(part)[:6 if pilot else None]:
        f=verify(DIR/"zldata"/(k if teacher else "pre"+k))
        with np.load(f/(where+".npz"))as a:rows.append({t:a[t]for t in a.files})
    return {k:np.concatenate([s[k]for s in rows])for k in rows[0]}
def window(x):
    # Input: force error, xy error, current, torque, second moments, peak scores, commands.
    rms=lambda v:torch.linalg.vector_norm(v,dim=-2)/float(v.shape[-2])**.5
    slide=x[...,:21,:]
    return torch.cat([rms(x[...,15:16]),rms(slide[...,15:16]),
                torch.linalg.vector_norm(rms(x[...,16:18]),dim=-1,keepdim=True),
                torch.linalg.vector_norm(rms(slide[...,16:18]),dim=-1,keepdim=True),
                x[...,30:31].amax(-2),rms(x[...,18:30]),x[...,31:43].amax(-2)],-1)
def features(d):
    y=np.concatenate([d["ports"].reshape(*d["past"].shape[:-1],-1),d["past"]],-1)
    return y,d["diag"]
def scales(d,y):
    x=d["virtual"];h,f=features(d)
    h0,h1=stats(h);p0,p1=stats(f);s0,s1=stats(x[:,:,:1])
    rms=lambda a:np.sqrt(np.square(a,dtype=float).reshape(-1,a.shape[-1]).mean(0)).astype("f")
    diff=lambda a:a[:,:,1:]-a[:,:,:1]
    bound=np.r_[np.full(43,1.e-6),np.full(6,1.e-8)].astype("f")
    err=y-x
    energy=window(torch.as_tensor(y,dtype=torch.float32)).numpy()
    return dict(h0=h0,h1=h1,p0=p0,p1=p1,s0=s0,s1=s1,err=np.maximum(rms(err[:,:,:1]),bound),
        signal=np.maximum(rms(diff(x)),bound),mag=np.maximum(rms(diff(y)),bound),
        extra=np.maximum(rms(diff(err)),bound),mv=rms(d["moves"]).clip(1.e-7),
        energy=rms(diff(energy)).clip(1.e-7))
def design(d,s):
    h,f=features(d)
    return standard(h,s["h0"],s["h1"]),standard(f,s["p0"],s["p1"]),d["virtual"],d["moves"]
class Impulse(nn.Module):
    def __init__(self,k,s):
        super().__init__();self.key=k
        for key in ("s0","s1","err","signal","mag","extra","energy","mv"):
            self.register_buffer(key,torch.from_numpy(s[key]))
        self.hist=nn.Sequential(nn.Linear(197,112),nn.SiLU(),nn.Linear(112,80))
        self.memory=nn.GRU(80,96,batch_first=True)
        self.seed=nn.Linear(42,96)
        self.orbit=nn.GRU(49,96,batch_first=True)
        self.common=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,49))
        self.mask=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,192))
        self.incoming=nn.Linear(55,96,bias=False)
        self.outgoing=nn.Linear(96,49,bias=False)
        self.back=nn.GRU(151,88,batch_first=True)
        self.take=nn.Linear(88,49)
        self.nonlin=nn.Sequential(nn.Linear(151,88),nn.SiLU(),nn.Linear(88,49))
        t=torch.arange(N);lag=t[:,None]-t[None]
        filters=[]
        for b in (0.,.40,.78,.94):
            filters.append((1.-b)*(b**lag.clamp_min(0))*(lag>=0))
        self.register_buffer("fir",torch.stack(filters))
    def forward(self,h,p,x,mv):
        count,g,c=x.shape[:3]
        z=self.memory(self.hist(h.flatten(0,1)),self.seed(p.flatten(0,1))[None].contiguous())[1]
        v=x.flatten(0,1)
        a=((v[:,0]-self.s0)/self.s1).clamp(-9.,9.)
        o=self.orbit(a,z)[0]
        e=self.common(o)[:,None]*self.err
        goal=mv[:,None].expand(-1,g,-1,-1,-1).flatten(0,1)
        drive=torch.cat([(v-v[:,:1])/self.signal,goal/self.mv],-1)
        if self.key in ("gru","uncentered"):
            # Same trajectory and the same action inputs, with unconstrained temporal nonlinearity.
            seq=torch.cat([o[:,None].expand(-1,c,-1,-1),drive],-1).flatten(0,1)
            q=self.take(self.back(seq)[0]).reshape_as(v)
            residual=q-q[:,:1]if self.key=="gru"else q
        else:
            before,after=self.mask(o).chunk(2,-1)
            # For fixed state this map is linear in physical response deviations and applied edits.
            u=self.incoming(drive)*(1.+torch.tanh(before)[:,None])
            y=torch.einsum("hts,bcshe->bcthe",self.fir,u.reshape(-1,c,N,4,24)).flatten(-2)
            residual=self.outgoing(y*(1.+torch.tanh(after)[:,None]))
        pred=v+e+self.extra*residual
        return torch.cat([project(pred[...,:43]),pred[...,43:]],-1).reshape_as(x)
    def loss(self,h,p,x,u,y):
        v=self(h,p,x,u)
        rho=lambda a:torch.sqrt(.04+a.square())-.2
        diff=lambda a:a[:,:,1:]-a[:,:,:1]
        err=v-y
        common=err.mean(2,keepdim=True)
        cost=rho(common/self.err).mean()+.35*rho(err/self.err).mean()
        if self.key=="pooled":return cost
        # Two scalar normalizers per perturbation, derived from legal input and fixed scales.
        size=(u[:,1:]/self.mv).square().mean((2,3),keepdim=True).sqrt().clamp(.035,3.)[:,None]
        act=diff(err)/self.extra/size
        center=(err-common)/self.extra
        loss=cost+.18*rho(center).mean()+.59*rho(act).mean()+.20*rho(act[...,0]).mean()
        loss+=.19*rho(act[...,43:]).mean()
        metric=diff(window(v)-window(y))/self.energy/size.squeeze(-1)
        if self.key!="noenergy":
            loss+=.34*rho(metric).mean()+.20*rho(metric[...,1]).mean()
        if self.key!="nodual":
            loss+=.21*rho(act[:,1]-act[:,0]).mean()
            if self.key!="noenergy":loss+=.12*rho(metric[:,1]-metric[:,0]).mean()
        return loss
@torch.no_grad()
def contract(net,x):
    h,p,v,u=x;z=net(*x)
    f=lambda x,y:net(h,p,x,y)
    V=v.clone();U=u.clone()
    V[:,:,1]=v[:,:,0];U[:,1]=u[:,0]
    q=f(V,U);zero=abs(q[:,:,1]-q[:,:,0]).max()
    V=v.clone();U=u.clone();V[:,:,:,17:]+=1.e-4;U[:,:,17:]+=.0001
    causal=abs(f(V,U)[:,:,:,:17]-z[:,:,:,:17]).max()
    order=[0,2,6,3,1,5,4]
    a=f(v[:,:,order],u[:,order])
    perm=abs(a-z[:,:,order]).max()
    # Changing an unrelated branch must not change a policy under evaluation.
    V=v.clone();V[:,:,2:]+=.01
    independence=abs(f(V,u)[:,:,:2]-z[:,:,:2]).max()
    assert torch.isfinite(z).all()and max(zero,causal,perm,independence)<1.e-6
    return [float(a)for a in (zero,causal,perm,independence)]
def fit(k,j,out,steps=STEPS,small=False):
    setup(j);start=time.perf_counter()
    d=read("fit",small);y=read("fit",small,True)["truth"]
    assert np.all(d["moves"][:,0]==0.)
    s=scales(d,y);model=Impulse(k,s)
    x=design(d,s);log=optimize(model,(*x,y),steps,20,j)
    model.cpu().eval();test=contract(model,tensors([z[:2]for z in x],"cpu"))
    info=dict(kind=k,seed=j,steps=len(log),parents=len(y),checks=test,
        final=float(log[-60:,0].mean()),memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start)
    if out is not None:
        torch.save(model.state_dict(),out/"weights.pt");save(out/"scale.npz",**s);save(out/"train.npz",trace=log)
        result(info)
    return info
def models(k,device="cpu"):
    group=[]
    for j in SEEDS:
        p=verify(DIR/"zlfit"/label(k,j))
        s=dict(np.load(p/"scale.npz"));m=Impulse(k,s)
        m.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        group.append((m.to(device).eval(),s))
    return group
def plan():
    src=FL+tuple(DIR/"zldata"/(mode+k)/"done.json"for k in batches("fit")for mode in ("pre",""))
    return {label(k,j):Task("mx_zlfit.py",(k,j),files=src,gpu=10000)for j in SEEDS for k in MODES}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
