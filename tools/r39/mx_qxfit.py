"""B: history assimilator and counterfactual response. Training unit = complete 2x4 parent."""
from pathlib import Path
import os,sys,time,numpy as np
from mx_flow import Task,DIR,result,dep,verify
from kv_learn import arrays,intervals,setup,stats,standard,optimize,nn,torch,tensors,save
from kv_predict import INDS,project,RFILES
METHODS=("coupled","nodual","onepacket","gru","level")
INIT=(47101,47102,47103)
STEPS=1800
def data(split,pilot=False):
    v=arrays(split,"prefix",["virtual","obs","hidden","hyp"],pilot)
    u=arrays(split,"targets",["trace","state"],pilot)
    x=intervals(v["virtual"])[...,5:,:]
    y=intervals(u["trace"])[...,25:,:43]
    assert x.shape[-2:]==(39,49) and y.shape[:-1]==x.shape[:-1]
    return v["obs"],v["hidden"],v["hyp"],x,y,u["state"][:,:,0,:25]
def scales(a,h,g,x,y,state):
    m,v=stats(np.concatenate([a,h],-1));u,w=stats(x)
    raw=x[...,:43];_,dev=stats(y-raw)
    _,eff=stats(y[:,:,1:]-y[:,:,:1])
    _,change=stats(np.diff(x,axis=-2))
    return dict(m=m,v=v,u=u,w=w,dev=dev.clip(2.e-4),eff=eff.clip(2.e-4),change=change.clip(1.e-5))
def encode(a,h,g,x,s):
    past=standard(np.concatenate([a,h],-1),s["m"],s["v"])
    j=a[...,6:].reshape(*a.shape[:-1],6,10)
    anchor=np.concatenate([a[...,:1],j[...,2],j[...,3]],-1)
    world=np.eye(3,dtype="f")[g.astype(int)]
    diff=np.diff(x,axis=-2,prepend=x[...,:1,:])
    return (past,anchor,world,standard(x,s["u"],s["w"]),np.clip(diff/s["change"],-6.,6.),x[...,:43])
class Observer(nn.Module):
    def __init__(self,key,s):
        super().__init__();self.key=key
        self.read=nn.Sequential(nn.Linear(178,96),nn.SiLU(),nn.Linear(96,64))
        self.history=nn.GRU(64,64,batch_first=True)
        self.update=nn.Linear(64,26)
        self.prior=nn.Linear(80,80)
        self.forecast=nn.GRU(98,80,batch_first=True)
        self.ax=nn.GRU(94,32,batch_first=True)
        self.readout=nn.Sequential(nn.Linear(112,48),nn.SiLU(),nn.Linear(48,6))
        self.tip=nn.Linear(112,7)
        self.direct=nn.Sequential(nn.Linear(80,96),nn.SiLU(),nn.Linear(96,43))
        self.register_buffer("unit",torch.tensor([.06]+[.004]*6+[.012]*6))
        for k in ("dev","eff"):self.register_buffer(k,torch.from_numpy(s[k]))
        self.register_buffer("idx",torch.as_tensor(INDS))
    def assimilate(self,past,anchor):
        # All methods see the same frozen causal reader. Remove only the new memory in onepacket.
        q=self.read(past.flatten(0,1))
        z=self.history(q)[0] if self.key!="onepacket" else q
        correction,reliability=self.update(z).chunk(2,-1)
        innovation=correction*reliability.sigmoid()
        state=anchor+self.unit*innovation.reshape_as(anchor)
        return torch.cat((z[:,-1],innovation[:,-1]),-1),state
    def forward(self,past,anchor,g,x,dx,z):
        ctx,state=self.assimilate(past,anchor)
        init=self.prior(torch.cat((ctx,g.flatten(0,1)),-1))
        init=init.repeat_interleave(x.shape[2],0)
        v=x.flatten(0,2);dv=dx.flatten(0,2)
        h=self.forecast(torch.cat((v,dv),-1),init[None].contiguous())[0]
        if self.key=="gru":
            raw=self.direct(h)
        else:
            b,t=h.shape[:2]
            a=h[:,None].expand(-1,6,-1,-1)
            local=torch.cat([v[:,:,self.idx].transpose(1,2),dv[:,:,self.idx].transpose(1,2),a],-1)
            r=self.ax(local.reshape(-1,t,94))[0].reshape(b,6,t,32)
            j=self.readout(torch.cat((a,r),-1)).permute(0,2,3,1)
            f=self.tip(torch.cat((h,r.mean(1)),-1))
            raw=torch.cat((f[:,:,:3],j[:,:,:2].flatten(-2),f[:,:,3:6],j[:,:,2:4].flatten(-2),
                           f[:,:,6:],j[:,:,4:].flatten(-2)),-1)
        return project(z+self.dev*raw.reshape_as(z)),state
    def loss(self,past,anchor,g,x,dx,z,y,truth):
        out,state=self(past,anchor,g,x,dx,z)
        rho=lambda v:((v.square()+.04).sqrt()-.2).mean()
        err=out-y
        peak=out[...,30:].amax(-2)-y[...,30:].amax(-2)
        loss=rho(err/self.dev)+.18*rho(peak/self.dev[30:])+.20*rho((state-truth)/self.unit)
        if self.key!="level":
            d=(err[:,:,1:]-err[:,:,:1])/self.eff
            p=(peak[:,:,1:]-peak[:,:,:1])/self.eff[30:]
            loss=loss+.40*rho(d)+.20*rho(p)
            if self.key!="nodual":loss=loss+.25*rho(d[:,1]-d[:,0])+.12*rho(p[:,1]-p[:,0])
        return loss
def label(k,j):return f"{k}_{j}"
def fit(k,j,out,steps=STEPS):
    setup(j);start=time.perf_counter()
    d=data("fit",steps<100);s=scales(*d)
    inputs=(*encode(*d[:4],s),*d[4:])
    model=Observer(k,s);log=optimize(model,inputs,steps,16,j)
    model=model.cpu().eval()
    X=tensors([v[:2] for v in inputs[:-2]],"cpu")
    with torch.no_grad():
        a,state=model(*X)
        changed=[v.clone()for v in X]
        for v in changed[3:]:v[...,15:,:]+=1.
        c=model(*changed)[0]
        gap=float(abs(a[...,:15,:]-c[...,:15,:]).max())
        assert gap<1.e-6 and torch.isfinite(a).all()
    info=dict(model=k,seed=j,parents=len(inputs[0]),steps=len(log),prefix_gap=gap,
              last=float(log[-40:,0].mean()),seconds=time.perf_counter()-start,
              memory_MiB=torch.cuda.max_memory_allocated()/1048576)
    if out is not None:
        torch.save(model.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"loss.npz",train=log)
        result(info)
    return info
def restore(k,j):
    p=verify(DIR/"qxfit"/label(k,j))
    s=dict(np.load(p/"spec.npz"))
    net=Observer(k,s);net.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
    return net.eval(),s
def plan():
    return {label(k,j):Task("mx_qxfit.py",(k,j),files=RFILES,gpu=8500)for j in INIT for k in METHODS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
