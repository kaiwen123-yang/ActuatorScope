"""Intervention response through a state-dependent, stable diagonal recurrence.
Training uses only the signed dual-mechanism trajectories from ZL."""
from mx_zlfit import (Impulse,nn,project,contract,scales,design,window,read,batches,FL,
               torch,setup,save,tensors,optimize,DIR,verify,label,result,Task,models)
import numpy as np,os,sys,time
from pathlib import Path
KINDS=("decay","fixed","curved","simpler","recurrent","single")
SEEDS=(49901,49902,49903)
STEPS=3400
DF=FL+("mx_zpdecay.py",)
class Response(Impulse):
    def __init__(self,key,s):
        super().__init__(key,s)
        self.damping=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,8))
        self.nonlin=nn.Linear(55,96,bias=False)
        t=torch.arange(39);dt=t[:,None]-t[None]
        self.register_buffer("causal",(dt>=0).float())
        self.register_buffer("phase",torch.stack([1.-(dt%2).float()*2. if q<0 else torch.ones_like(dt).float()
            for q in (1,1,-1,1,1,-1,1,1)]))
        self.register_buffer("tau0",torch.tensor([.003,.20,.35,.53,.72,.79,.89,.972]))
    def kernel(self,o):
        # In h_t = a_t h_{t-1} + (1-|a_t|) d_t, |a_t|<1.
        # Parallel expansion of this exact recurrence in log space, including alternating signs.
        z=self.damping(o) if self.key!="fixed"else o[:,:,:8]*0.
        tau=(torch.logit(self.tau0)+1.65*z.tanh()).sigmoid().clamp(.001,.994).transpose(1,2)
        total=tau.log().cumsum(-1)
        ratio=(total[:,:,:,None]-total[:,:,None,:]).clamp(max=0.).exp()
        return ratio*(1.-tau[:,:,None,:])*self.causal*self.phase
    def forward(self,h,p,x,mv):
        n,g,c=x.shape[:3]
        z=self.memory(self.hist(h.flatten(0,1)),self.seed(p.flatten(0,1))[None].contiguous())[1]
        v=x.flatten(0,1)
        o=self.orbit(((v[:,0]-self.s0)/self.s1).clamp(-9.,9.),z)[0]
        e=self.common(o)[:,None]*self.err
        u=mv[:,None].expand(-1,g,-1,-1,-1).flatten(0,1)
        drive=torch.cat([(v-v[:,:1])/self.signal,u/self.mv],-1)
        if self.key=="recurrent":
            seq=torch.cat([o[:,None].expand(-1,c,-1,-1),drive],-1).flatten(0,1)
            t=self.take(self.back(seq)[0]).reshape_as(v)
            residual=t-t[:,:1]
        else:
            a,b=self.mask(o).chunk(2,-1)
            q=self.incoming(drive)*(1.+a.tanh()[:,None])
            if self.key=="curved":
                # Zero first-order correction at the hold, finite-amplitude saturation away from it.
                q=q*(1.+.75*self.nonlin(drive).tanh())
            y=torch.einsum("bhts,bcshe->bcthe",self.kernel(o),q.reshape(-1,c,39,8,12)).flatten(-2)
            residual=self.outgoing(y*(1.+b.tanh()[:,None]))
        pred=v+e+self.extra*residual
        return torch.cat([project(pred[...,:43]),pred[...,43:]],-1).reshape_as(x)
    def loss(self,h,p,x,u,y):
        v=self(h,p,x,u)
        rho=lambda a:torch.sqrt(.04+a.square())-.2
        diff=lambda a:a[:,:,1:]-a[:,:,:1]
        err=v-y
        drift=err[:,:,:1]
        size=(u[:,1:]/self.mv).square().mean((2,3),keepdim=True).sqrt().clamp(.025,3.)[:,None]
        act=diff(err)/self.extra/size
        loss=rho(drift/self.err).mean()+.19*rho(err/self.err).mean()+.5*rho(act).mean()
        loss+=.2*rho(act[...,0]).mean()+.16*rho(act[...,43:]).mean()
        w,z=window(v),window(y)
        unit=self.energy*size.squeeze(-1)
        pred=diff(w)/unit;truth=diff(z)/unit
        residual=pred-truth
        loss+=.36*rho(residual).mean()+.20*rho(residual[...,1]).mean()
        if self.key!="single":
            loss+=.19*rho(act[:,1]-act[:,0]).mean()+.15*rho(residual[:,1]-residual[:,0]).mean()
        if self.key!="simpler":
            # A change near the scale of numerical error carries little directional evidence.
            # Favor correct signs near an active constraint; also learn the local odd derivative.
            truth0=truth[...,2:];pred0=pred[...,2:]
            cert=(truth0.abs()/.15).clamp(max=1.)
            loss+=.21*(cert*nn.functional.softplus(-truth0.sign()*pred0*3.)).mean()
            # ZL action order 0,+u,-u,u/4,1.75u,+w,-w.
            odd=act[:,:,0::4]-act[:,:,1::4]
            loss+=.12*rho(odd).mean()
        return loss
def check(net):
    if net.key=="recurrent":return 0.
    with torch.no_grad():
        o=torch.randn(3,39,96);kernel=net.kernel(o)
        z=net.damping(o)if net.key!="fixed"else o[:,:,:8]*0.
        tau=(torch.logit(net.tau0)+1.65*z.tanh()).sigmoid().clamp(.001,.994).transpose(1,2)
        assert not torch.triu(kernel,diagonal=1).any() and kernel.abs().sum(-1).max()<1.0001
        d=torch.randn(3,8,39);seq=[];v=0.
        for k in range(39):
            v=net.phase[:,1,0]*tau[:,:,k]*v+(1.-tau[:,:,k])*d[:,:,k];seq.append(v)
        gap=(torch.stack(seq,-1)-torch.einsum("bhts,bhs->bht",kernel,d)).abs().max()
        assert gap<5.e-5,gap
        return float(gap)
def fit(k,j,out=None,steps=STEPS):
    start=time.perf_counter();setup(j)
    d=read("fit",steps<100);y=read("fit",steps<100,True)["truth"]
    scale=scales(d,y);x=design(d,scale);net=Response(k,scale)
    loss=optimize(net,(*x,y),steps,18,j)
    net.cpu().eval()
    tst=contract(net,tensors([z[:2]for z in x],"cpu"));err=check(net)
    info=dict(kind=k,seed=j,steps=len(loss),parents=len(y),checks=tst,recurrence=err,
           last=float(loss[-60:,0].mean()),memory_mb=torch.cuda.max_memory_allocated()/1.e6,
           elapsed=time.perf_counter()-start)
    if out:
        torch.save(net.state_dict(),out/"net.pt");save(out/"spec.npz",**scale);save(out/"trace.npz",trace=loss)
        result(info)
    return info
def group(k,dev="cpu"):
    if k not in KINDS:return models(k,dev)
    arr=[]
    for j in SEEDS:
        f=verify(DIR/"zpdecay"/label(k,j));s=dict(np.load(f/"spec.npz"))
        net=Response(k,s);net.load_state_dict(torch.load(f/"net.pt",map_location="cpu",weights_only=True))
        arr.append((net.to(dev).eval(),s))
    return arr
def plan():
    src=DF+tuple(DIR/"zldata"/(mode+k)/"done.json"for k in batches("fit")for mode in ("pre",""))
    return {label(k,j):Task("mx_zpdecay.py",(k,j),files=src,gpu=8500)for j in SEEDS for k in KINDS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
