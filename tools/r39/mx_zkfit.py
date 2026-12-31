"""Anchored counterfactual response with separate common and differential scales.
A batch is composed of complete parents: two mechanisms by four actions.
"""
from kv_learn import (arrays,intervals,setup,stats,standard,optimize,nn,torch,np,tensors,save)
from kv_predict import INDS,project,RFILES
from mx_flow import DIR,Task,verify,dep,result
from pathlib import Path
import sys,time,os
MODELS=("separate","nodual","single","local","gru","level")
SEEDS=(48101,48102,48103)
STEPS=2400
FF=RFILES+("mx_zkfit.py",)
def data(split="fit",pilot=False):
    v=arrays(split,"prefix",["virtual","obs","hidden","hyp"],pilot)
    y=arrays(split,"targets",["trace","state"],pilot)
    z=intervals(v["virtual"])[...,5:,:]
    target=intervals(y["trace"])[...,25:,:]
    return v["obs"],v["hidden"],v["hyp"],z,target,y["state"][:,:,0,:25]
def scale(a,h,g,x,y,state):
    m,v=stats(np.concatenate((a,h),-1));u,w=stats(x)
    _,ht=stats(np.diff(x,axis=-2))
    delta=lambda t:t[:,:,1:]-t[:,:,:1]
    rms=lambda t:np.sqrt(np.square(t,dtype=float).reshape(-1,t.shape[-1]).mean(0)).astype("f")
    floor=np.r_[np.full(43,2.e-5),np.full(6,1.e-6)].astype("f")
    E=y-x
    return dict(m=m,v=v,u=u,w=w,dx=ht,dev=np.maximum(rms(E),floor),rel=np.maximum(rms(delta(E)),floor),
                action=np.maximum(rms(delta(x)),floor),size=np.maximum(rms(delta(y)),floor))
def inputs(a,h,g,x,s):
    state=standard(np.concatenate((a,h),-1),s["m"],s["v"])
    j=a[...,6:].reshape(*a.shape[:-1],6,10)
    anchor=np.concatenate([a[...,:1],j[...,2],j[...,3]],-1)
    return state,anchor,np.eye(3,dtype="f")[g],x
def robust(x):return (torch.sqrt(.04+x.square())-.2).mean()
class Separate(nn.Module):
    def __init__(self,k,s):
        super().__init__();self.key=k
        for name in ("u","w","dev","rel","action","size","dx"):
            self.register_buffer(name,torch.tensor(s[name]))
        self.register_buffer("axis",torch.tensor(INDS))
        self.register_buffer("su",torch.tensor([.06]+[.004]*6+[.012]*6))
        self.obs=nn.Sequential(nn.Linear(178,96),nn.SiLU(),nn.Linear(96,64))
        self.memory=nn.GRU(64,64,batch_first=True)
        self.read=nn.Linear(64,26);self.init=nn.Linear(80,80)
        self.shared=nn.GRU(98,80,batch_first=True)
        self.mean_head=nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,49))
        self.response=nn.GRU(129,80,batch_first=True)
        self.ports=nn.GRU(94,24,batch_first=True)
        self.joint=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,7))
        self.environment=nn.Linear(104,7)
        self.flat=nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,49))
    def forward(self,past,anchor,g,x):
        # Never pool candidate slots in a forward pass. The first slot is the same physical hold.
        o=self.memory(self.obs(past.flatten(0,1)))[0]
        e,r=self.read(o).chunk(2,-1);update=e*r.sigmoid()
        state=anchor+self.su*update.reshape_as(anchor)
        h=self.init(torch.cat([o[:,-1],update[:,-1],g.flatten(0,1)],-1))
        v=x.flatten(0,1)
        b,c,t,_=v.shape
        src=v if self.key=="single" else v[:,:1]
        drift=torch.diff(src,dim=2,prepend=src[:,:,:1])
        feat=torch.cat(((src-self.u)/self.w,drift/self.dx),-1).clamp(-8.,8.)
        M=self.shared(feat.flatten(0,1),h.repeat_interleave(src.shape[1],0)[None].contiguous())[0]
        absolute=self.mean_head(M).reshape_as(src)*self.dev
        if self.key=="single":out=v+absolute
        else:
            # Counterfactual residual predicts only what the causal virtual trajectory missed.
            shared=M[:,None].expand(-1,c,-1,-1)
            d=(v-v[:,:1])/self.action
            d=torch.asinh(d)
            a=self.response(torch.cat((shared,d),-1).flatten(0,1))[0]
            if self.key=="gru":raw=self.flat(a)
            else:
                # Each joint observes its own predicted motion, current and shaft response.
                local=d.flatten(0,1)[:,:,self.axis].transpose(1,2)
                ref=((v[:,:1]-self.u)/self.w).clamp(-8.,8.).expand(-1,c,-1,-1)
                prev=ref.flatten(0,1)[:,:,self.axis].transpose(1,2)
                ctx=a[:,None].expand(-1,6,-1,-1)
                port=self.ports(torch.cat([local,prev,ctx],-1).flatten(0,1))[0].reshape(b*c,6,t,24)
                mix=port.mean(1)
                joint=self.joint(torch.cat((ctx,port,mix[:,None].expand_as(port)),-1)).permute(0,2,3,1)
                common=self.environment(torch.cat((a,mix),-1))
                raw=torch.cat((common[:,:,:3],joint[:,:,:2].flatten(-2),common[:,:,3:6],
                     joint[:,:,2:4].flatten(-2),common[:,:,6:],joint[:,:,4:].flatten(-2)),-1)
            raw=raw.reshape_as(v)
            response=(raw-raw[:,:1])*self.rel
            if self.key=="local":
                # Direct residual without anchoring. Keep the architecture and loss.
                response=raw*self.rel
            out=v+absolute+response
        x0=out.reshape_as(x)
        return torch.cat((project(x0[...,:43]),x0[...,43:]),-1),state
    def loss(self,past,anchor,g,x,y,state):
        v,est=self(past,anchor,g,x);err=v-y
        f=robust(err/self.dev)+.20*robust((est-state)/self.su)
        if self.key=="level":return f
        # Orthogonal common and within-parent projections. Grouping is loss-only.
        c=err.mean(2,keepdim=True)
        f=f+.15*robust(c/self.dev)+.68*robust((err-c)/self.rel)
        diff=(err[:,:,1:]-err[:,:,:1])/self.rel
        f=f+.28*robust(diff)+.20*robust(diff[...,:1])+.24*robust(diff[...,43:])
        energy=lambda q:torch.cat((torch.linalg.vector_norm(q[...,15:30],dim=-2)/(39**.5),
                                    q[...,30:43].amax(-2)),-1)
        p=(energy(v)-energy(y))/self.size[15:43]
        p=p[:,:,1:]-p[:,:,:1]
        f=f+.30*robust(p)
        if self.key!="nodual":
            f=f+.32*robust(diff[:,1]-diff[:,0])+.15*robust(p[:,1]-p[:,0])
        return f
def label(k,j):return f"{k}_{j}"
@torch.no_grad()
def checks(net,x):
    y=net(*x)[0];assert torch.isfinite(y).all()
    f=lambda t:net(*x[:-1],t)[0]
    t=x[-1].clone();t[...,19:,:]+=.01
    tail=float(abs(f(t)[...,:19,:]-y[...,:19,:]).max())
    t=x[-1].clone();t[:,:,2]=t[:,:,0];v=f(t)
    equal=float(abs(v[:,:,2]-v[:,:,0]).max())
    swap=[0,3,1,2]
    order=float(abs(f(x[-1][:,:,swap])-y[:,:,swap]).max())
    assert max(tail,equal,order)<1.e-6,(tail,equal,order)
    return dict(prefix=tail,duplicate=equal,permutation=order)
def fit(k,j,out,steps=STEPS):
    setup(j);t=time.perf_counter();d=data("fit",steps<100);s=scale(*d)
    net=Separate(k,s);x=inputs(*d[:4],s)
    log=optimize(net,(*x,*d[4:]),steps,18,j)
    net=net.cpu().eval()
    test=checks(net,tensors([q[:2]for q in x],"cpu"))
    info=dict(mode=k,seed=j,n=len(x[0]),steps=len(log),end=float(log[-64:,0].mean()),
              wall=time.perf_counter()-t,memory_mb=torch.cuda.max_memory_allocated()/1.e6,**test)
    if out is not None:
        torch.save(net.state_dict(),out/"model.pt");save(out/"spec.npz",**s);save(out/"log.npz",train=log)
        result(info)
    return info
def load(k,j):
    p=verify(DIR/"zkfit"/label(k,j))
    s=dict(np.load(p/"spec.npz"));net=Separate(k,s)
    net.load_state_dict(torch.load(p/"model.pt",map_location="cpu",weights_only=True))
    return net.eval(),s
def plan():
    return {label(k,j):Task("mx_zkfit.py",(k,j),files=FF,gpu=8500)for j in SEEDS for k in MODELS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
