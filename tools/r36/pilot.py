"""AS-R36B shared-trunk screen. Offline causal next-command forecast, not a real controller."""
from common import *
import torch
from torch import nn
from torch.nn import functional as F
import argparse


WIDTH=128
INIT,ADD,ADAPT=320,192,160
SRC_BATCH,H_BATCH=1536,256
BUDGETS=(1,2,4,8)   # records per family
REV="dev36-v1"
BASE={"T1":"random","T1-F":"random","T2":"K","T3":"K","T4":"S",
      "T5":"P","T6":"Kplus","T5-X":"PX","T7":"Kplus","T7-K":"P"}
TRAIN_ALL={"T1","T3","T7-K","T7"}
DEVICE="cuda"
def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)
    torch.backends.cuda.matmul.allow_tf32=True

def sample(tag):
    with np.load(DATA/(tag+".npz"),allow_pickle=False) as a:
        return tuple(torch.as_tensor(a[k],device=DEVICE) for k in ("x","u","y","rec"))

def scales(batch,ix=None):
    x,u,y,_=batch
    if ix is not None:x,u,y=x[ix],u[ix],y[ix]
    return [v.square().mean(dims).sqrt().clamp_min(1e-5) for v,dims in
            ((x,(0,2)),(u,(0,)),(y,(0,)))]

def standardized(batch,scale):
    x,u,y,r=batch
    return ((x/scale[0][:,None]).clamp(-12,12),(u/scale[1]).clamp(-12,12),y/scale[2],r)

def odds(x):
    """Fixed first-order lag probes. q is the measured port. No command from the held-out future."""
    # Raw x[...,0] is q_t-q_prev. x[...,1]+x[...,0] is u_t-q_prev.
    dq=x[...,0]
    delta=x[...,1]+dq
    k=torch.tensor([.15,.50,.85,1.05],device=x.device)
    scale=(delta.square()+dq.square()+1.e-7).sqrt()
    resid=(dq.unsqueeze(-1)-delta.unsqueeze(-1)*k)/scale.unsqueeze(-1)
    logp=-1.5*resid.square()
    logp[...,0,:]=0.
    w=logp.cumsum(-2).softmax(-1)
    dw=w[...,1:,:]-w[...,:-1,:]
    # Unit virtual action change in each first-order branch. Evidence-weighted signed temporal features.
    v=(dw*k).sum(-1)
    return F.pad(v,(1,0)),w[...,-1,:]

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(WIDTH)
        self.qkv=nn.Linear(WIDTH,3*WIDTH)
        self.out=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.SiLU(),nn.Linear(2*WIDTH,WIDTH))

    def forward(self,x):
        b,t,_=x.shape
        q,k,v=self.qkv(self.ln(x)).view(b,t,3,4,WIDTH//4).permute(2,0,3,1,4).unbind()
        x=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,WIDTH))
        return x+self.ff(x)

class Shared(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        self.inp=nn.Linear(7,WIDTH)
        self.tpos=nn.Parameter(torch.randn(12,WIDTH)*.02)
        self.layers=nn.Sequential(Layer(),Layer(),Layer(),nn.LayerNorm(WIDTH))
        self.write=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.Tanh())
        self.act=nn.Sequential(nn.Linear(WIDTH+4,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))

    def forward(self,x,u,s):
        n,d,t,_=x.shape
        h=self.layers(self.inp(x.flatten(0,1))+self.tpos).view(n,d,t,WIDTH)
        # Same trainable parameter count. Plain averages event features, signed uses paired evidence.
        mem=(h*(s.unsqueeze(-1) if self.variant=="signed" else 1./t)).sum(2)
        return self.act(torch.cat([h[:,:,-1]+self.write(mem),u],-1))

class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.gain=nn.Parameter(torch.zeros(n,WIDTH))
        self.bias=nn.Parameter(torch.zeros(n,WIDTH))
        self.context=nn.Linear(WIDTH,WIDTH)
        self.head=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,2))
    def forward(self,h):
        z=h*(1+self.gain)+self.bias
        return self.head(z+self.context(z.mean(1,keepdim=True))).float()

def panel(tag,fit=None,base=None):
    b=sample(tag) if base is None else base
    scale=scales(b,fit) if isinstance(fit,torch.Tensor) or fit is None else fit
    x,u,y,r=standardized(b,scale)
    return (x,u,odds(b[0])[0],y),scale,r

def cpu_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

def fit(net,head,sets,seq,bs,seed,freeze=False):
    net.requires_grad_(not freeze)
    opt=torch.optim.AdamW(list(head.parameters())+([] if freeze else list(net.parameters())),lr=.0006,weight_decay=.01,fused=True)
    rng=torch.Generator(device=DEVICE).manual_seed(seed)
    losses=[]
    for step,tag in enumerate(seq):
        (x,u,s,y),idx=sets[tag]
        pick=torch.randint(len(x) if idx is None else len(idx),(bs,),device=DEVICE,generator=rng)
        if idx is not None:pick=idx[pick]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            h=net(x[pick],u[pick],s[pick])
            pred=head(h)
        loss=F.smooth_l1_loss(pred,y[pick],beta=.4)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],1.)
        opt.step()
        losses.append(loss.detach())
    vals=torch.stack(losses)
    check(torch.isfinite(vals).all().item(),"nonfinite loss")
    return float(vals[-16:].mean())

def source(variant,seed,name,sets,checkpoints):
    seed_all(seed)
    net=Shared(variant).cuda()
    if name=="random":return cpu_state(net)
    f=RUN/"models"/f"{variant}_{seed}_{name}.pt"
    sig=dict(mode=variant,seed=seed,name=name,rev=REV,code=sha(Path(__file__)),sources=checkpoints)
    if f.exists():
        data=torch.load(f,map_location="cpu",weights_only=True)
        check(data["sig"]==sig,"source mismatch")
        return data["state"]
    if name in ("S","K","root"):
        seq=[name]*(INIT+ADD) if name!="root" else ["S" if j%2 else "P" for j in range(INIT)]
    else:
        root=source(variant,seed,"root",sets,{k:checkpoints[k] for k in ("S","P")})
        net.load_state_dict(root)
        seq=["S" if j%2 else ("K" if name=="Kplus" else name) for j in range(ADD)]
    seed_all(seed+100)
    head=Head(1).cuda()
    loss=fit(net,head,sets,seq,SRC_BATCH,seed+200)
    st=cpu_state(net);tmp=f.with_suffix(".part")
    torch.save(dict(sig=sig,state=st,loss=loss),tmp);tmp.replace(f)
    print("SOURCE",variant,seed,name,loss,round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    return st

@torch.inference_mode()
def score(net,head,dev,scale,r):
    x,u,s,y=dev
    pred=torch.cat([head(net(x[i:i+256],u[i:i+256],s[i:i+256])) for i in range(0,len(x),256)])
    check(torch.isfinite(pred).all().item(),"prediction")
    return aggregate((pred-y)*scale[2],r)

def aggregate(err,r):
    out=[]
    for j in range(12):
        a=err[r==j].abs()
        check(len(a)>0,"missing H evaluation group")
        out.append([a[...,0].mean()*1e3,a[...,1].mean(),a[...,1].amax()])
    return torch.stack([torch.stack(row) for row in out]).cpu().numpy().astype(float)

def choose(r,family,n,seed):
    rng=np.random.default_rng(seed)
    ids=np.concatenate([rng.permutation(np.flatnonzero(family==k))[:n] for k in range(12)])
    check(len(set(ids))==12*n,"nested split")
    return torch.nonzero(torch.isin(r,torch.tensor(ids,device=r.device))).flatten(),ids

def run(variant,seed,armset):
    verify();torch.set_num_threads(1)
    check(torch.cuda.is_available(),"CUDA required")
    torch.cuda.set_per_process_memory_fraction(.23)
    check(variant in ("plain","signed") and seed in SEEDS,"run config")
    arms=armset.split(",")
    check(set(arms)<=set(BASE),"arm")
    needed=set(BASE[a] for a in arms)
    paths={"S":["S"],"P":["S","P"],"PX":["S","P","PX"],"K":["K"],"Kplus":["S","P","K"],"random":[]}
    use=sorted(set(k for arm in needed for k in paths[arm]))
    # Construct each source bank in a distinct invocation when strict no-K isolation is required.
    check(not ("K" in use and set(arms)&{"T1","T1-F","T4","T5","T5-X","T7-K"}),"K isolation")
    inputs={k:sha(DATA/(k+".npz")) for k in use}
    sets={k:(panel(k)[0],None) for k in use}
    models={k:source(variant,seed,k,sets,{j:inputs[j] for j in paths[k]}) for k in sorted(needed)}
    del sets
    train=sample("H_train")
    family=np.load(DATA/"families_train.npz")["family"]
    test=sample("H_validation")
    version=dict(rev=REV,code=sha(Path(__file__)),target=[sha(DATA/(x+".npz")) for x in ("H_train","H_validation","families_train")])
    for n in BUDGETS:
        ix,ids=choose(train[-1],family,n,seed)
        src,scale,_=panel("H_train",ix,train)
        val,_,rec=panel("H_validation",scale,test)
        for arm in arms:
            f=RUN/"models"/f"H_{variant}_{seed}_{arm}_{n}.pt"
            sig=dict(**version,variant=variant,seed=seed,n=n,arm=arm,sources={j:inputs[j] for j in paths[BASE[arm]]},ids=ids.tolist())
            if f.exists():
                check(torch.load(f,map_location="cpu",weights_only=True)["sig"]==sig,"changed config")
                continue
            seed_all(seed+301)
            net=Shared(variant).cuda();net.load_state_dict(models[BASE[arm]])
            head=Head(6).cuda()
            tic=time.monotonic()
            loss=fit(net,head,{"H":(src,ix)},["H"]*ADAPT,H_BATCH,seed+401,arm not in TRAIN_ALL)
            scores=score(net,head,val,scale,rec)
            if arm not in TRAIN_ALL:
                check(all(torch.equal(v,models[BASE[arm]][k]) for k,v in cpu_state(net).items()),"freeze")
            tmp=f.with_suffix(".part")
            torch.save(dict(sig=sig,head=cpu_state(head),net=cpu_state(net) if arm in TRAIN_ALL else {},
                loss=loss,scores=scores.tolist(),windows=len(ix),seconds=time.monotonic()-tic),tmp)
            tmp.replace(f)
            print("TARGET",variant,seed,arm,12*n,len(ix),scores.mean(0),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant");parser.add_argument("seed",type=int);parser.add_argument("arms")
    a=parser.parse_args();run(a.variant,a.seed,a.arms)
