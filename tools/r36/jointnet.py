"""E26B. Train causal six-axis observers; the 12-parameter estimate drives a shared nonlinear simulator."""
from common import *
import torch as t
from torch import nn
from torch.nn import functional as F
import coupled as c, sense26 as s, sixplant as arm
import sys
ROOT=s.e.ROOT/"learn"
ROOT.mkdir(exist_ok=True)
MODES=("plain","B","random","reverse","only")
VIEWS=("clean","single","burst","stale")
BATCH=128
STEPS=384

def signature():
    return np.array([sha(Path(__file__)),sha(Path(c.__file__)),*s.sig(),sha(OUT/"e26a.json")])

def fit_step(J,e,w,prior=None):
    # Coordinates are normalized by the simulated development ranges.
    A=J.transpose(1,2)*w[:,None]
    G=A@J+t.eye(12,device=e.device,dtype=e.dtype)*.6
    rhs=A@e.unsqueeze(-1)
    if prior is not None:rhs=rhs-.6*prior[...,None]
    return t.linalg.solve_ex(G,rhs).result.squeeze(-1)

def physical(J,e):
    x=fit_step(J,e,t.ones_like(e))
    robust=x
    for _ in range(3):
        r=e-(J@robust.unsqueeze(2)).squeeze(-1)
        robust=fit_step(J,e,1/(1+(r/1.5)**2))
    return x,robust

def observations(a,mode,device="cuda"):
    # This interface deliberately accepts no teacher or test response.
    required={"nominal","history","gravity","mass","q","M","jac",mode}
    z={k:t.as_tensor(a[k],dtype=t.float32,device=device) for k in required}
    obs=z[mode];scale=obs.new_tensor(s.STD)
    n=len(obs)
    J=z["jac"]*obs.new_tensor(s.D)/(scale[:,None])
    e=(obs-z["nominal"])/scale
    mat=J.reshape(n,288,12);err=e.flatten(1)
    initial,robust=physical(mat,err)
    r=(err-(mat@initial[...,None]).squeeze(-1)).view(n,24,6,2)
    M=z["M"];std=M.diagonal(dim1=1,dim2=2).sqrt()
    corr=M/(std[:,:,None]*std[:,None,:])
    own=J.view(n,24,6,2,2,6)
    local=t.einsum("btijki->btijk",own)
    other=(own.square().sum(-1)-local.square()).clamp_min(0).sqrt()
    meta=t.cat([z["q"][:,:,None],z["gravity"][:,:,None],std.log()[:,:,None],corr,
        initial.view(n,2,6).transpose(1,2).clamp(-4,4),robust.view(n,2,6).transpose(1,2).clamp(-4,4),
        z["mass"].view(n,1,1).expand(-1,6,1)],-1)
    feat=t.cat([z["history"][...,None],obs,e,r,r.abs(),local.flatten(3),other.flatten(3),
                meta[:,None].expand(-1,24,-1,-1)],-1)
    check(feat.shape==(n,24,6,31) and t.isfinite(feat).all().item(),"causal inputs")
    return feat,mat,err,corr,initial,robust

def select(a,mode):
    return {k:a[k] for k in ("nominal","history","gravity","mass","q","M","jac",mode)}

class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in MODES,"mode");self.mode=mode
        self.start=nn.Linear(31,64)
        self.time=nn.Parameter(t.randn(24,64)*.01)
        self.axis=nn.Parameter(t.randn(6,64)*.01)
        self.blocks=nn.Sequential(c.Block(),c.Block(),c.Block(),nn.LayerNorm(64))
        self.mix=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.LayerNorm(64))
        if mode=="random":
            self.requires_grad_(False)
        self.gate=nn.Linear(64,2)
        self.head=nn.Sequential(nn.Linear(64*3,96),nn.SiLU(),nn.Linear(96,2))
        for layer in (self.gate,self.head[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        if mode=="only":self.head.requires_grad_(False)

    def forward(self,features,J,e,corr):
        n=len(J)
        h=self.start(features)+self.time[None,:,None,:]+self.axis[None,None]
        x=self.blocks(h.transpose(1,2).reshape(n*6,24,64)).view(n,6,24,64).transpose(1,2)
        neighbours=corr@x.transpose(1,2).reshape(n,6,-1)
        neighbours=neighbours.view(n,6,24,64).transpose(1,2)
        x=x+self.mix(t.cat([x,neighbours],-1))
        w=2*self.gate(x).sigmoid()
        reads=(w.transpose(1,2).transpose(2,3)@x.transpose(1,2))/w.sum(1).clamp_min(1e-6)[:,:,:,None]
        update=self.head(t.cat([x[:,-1],reads.flatten(2)],2)).transpose(1,2).flatten(1)
        weights=w if self.mode!="reverse" else w.flip(1)
        if self.mode=="plain":weights=t.ones_like(weights)
        x=fit_step(J,e,weights.flatten(1))
        if self.mode!="only":x=x+.60*update.tanh()
        return x.clamp(-1.15,1.15)

def setup(seed):
    t.set_num_threads(1);t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.16)

def packet(mode,seed):
    p=ROOT/f"{mode}_{seed}.pt"
    return p,dict(mode=mode,seed=seed,code=signature().tolist(),steps=STEPS,batch=BATCH)

def model(mode,seed,device="cuda"):
    p,tag=packet(mode,seed)
    ck=t.load(p,map_location=device,weights_only=True)
    check(ck["tag"]==tag,"checkpoint")
    net=Net(mode).to(device);net.load_state_dict(ck["model"])
    return net.eval(),ck["scale"]

def train(seed,modes,smoke=False):
    verify();setup(seed)
    a=s.data("fit")
    # Each parent appears in two training views, clean and one corrupted event on two axes.
    batch=[observations(select(a,k),k) for k in ("clean","single")]
    feat,J,e,M=[t.cat(v,0) for v in zip(*batch)][:4]
    truth=t.as_tensor(a["truth"]/s.D,dtype=t.float32,device="cuda").repeat(2,1)
    mu,sd=feat.mean((0,1,2)),feat.std((0,1,2)).clamp_min(1e-5)
    feat=((feat-mu)/sd).clamp(-8,8)
    del batch,a
    for mode in modes:
        setup(seed)
        p,tag=packet(mode,seed)
        if not smoke and p.exists():
            check(t.load(p,map_location="cpu",weights_only=True)["tag"]==tag,"cached")
            continue
        net=Net(mode).cuda()
        opt=t.optim.AdamW([v for v in net.parameters() if v.requires_grad],lr=.0007,weight_decay=.01,fused=True)
        rng=t.Generator(device="cuda").manual_seed(seed+922)
        draws=t.randint(len(feat),(STEPS,BATCH),generator=rng,device="cuda")
        resume=p.with_suffix(".resume");start=0
        if resume.exists() and not smoke:
            z=t.load(resume,weights_only=True,map_location="cuda")
            check(z["tag"]==tag,"resume")
            net.load_state_dict(z["model"]);opt.load_state_dict(z["opt"]);start=z["step"]
        for j in range(start,5 if smoke else STEPS):
            ix=draws[j]
            params=net(feat[ix],J[ix],e[ix],M[ix])
            diff=params-truth[ix]
            response=(J[ix]@diff.unsqueeze(2)).squeeze(-1)
            huber=lambda x:F.smooth_l1_loss(x,t.zeros_like(x),beta=.2)
            loss=huber(diff)+.08*huber(response)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if smoke or (j+1)%96==0:
                check(t.isfinite(norm).item() and t.isfinite(loss).item(),"optimizer")
                if not smoke:c.persist(resume,dict(model=net.state_dict(),tag=tag,opt=opt.state_dict(),step=j+1))
                print(mode,seed,j+1,float(loss.detach()),t.cuda.max_memory_allocated()//2**20,flush=True)
        if not smoke:c.persist(p,dict(model=net.state_dict(),tag=tag,scale=(mu,sd)))
        print("finished",mode,seed,flush=True)

@t.inference_mode()
def infer(a,nets,mode):
    feat,J,e,M,initial,robust=observations(select(a,mode),mode)
    vals={"nominal":t.zeros_like(initial),"ls":initial.clamp(-1.15,1.15),"irls":robust.clamp(-1.15,1.15)}
    for key,(net,(mu,sd)) in nets.items():
        x=((feat-mu)/sd).clamp(-8,8)
        vals[key]=t.cat([net(*args) for args in zip(*(z.split(256) for z in (x,J,e,M)))])
    out={k:y.cpu().numpy().astype(float)*s.D for k,y in vals.items()}
    check(all(np.isfinite(x).all() for x in out.values()),"finite prediction")
    return out

if __name__=="__main__":
    if sys.argv[1]=="smoke":train(3601,("B",),True)
    else:train(int(sys.argv[1]),MODES[int(sys.argv[2])::2])
