"""Conditional distribution over continuous electromechanical causes and transition modes."""
from common import *
import torch as t
from torch import nn
import torch.nn.functional as F
import b2_plant as b,b2_data as data,b2_inverse as inv,b2_features as feat,b2_tangent as tangent,coupled
import math,sys
from concurrent.futures import ThreadPoolExecutor

K=4
BATCH=96
STEPS=2304
MODES=("plain","query","effect","cross","joint","reverse","frozen","gru")
ROOT=b.HOME/"neural"
ROOT.mkdir(exist_ok=True)
def active():
    x=np.ones((6,16),dtype='f')
    x[:,6:15]=0
    x[[1,4],6:11]=1
    x[[2,4,5],11]=1
    x[[3,4,5],12:15]=1
    return x
GAP=np.zeros(16,dtype='f');GAP[11]=.35;GAP[12:15]=.22

def natural(z,gap):
    return t.atanh((z.sign()*((z.abs()-gap)/(1-gap)).clamp(0,.99999)))

def physical(v,gap):
    return gap*t.where(v>=0,1.,-1.)+(1-gap)*v.tanh()

def setup(seed,limit=.18):
    t.set_num_threads(1);t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.set_per_process_memory_fraction(limit)
        t.backends.cuda.matmul.allow_tf32=False

def signature():
    return [*feat.signature(),*tangent.sig(),sha(Path(__file__)),sha(Path(coupled.__file__)),
            sha(TOP/"experiments/r36/b2_learning.md")]
class Posterior(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in MODES,"variant")
        self.mode=mode
        self.embed=nn.Linear(23,64)
        self.time=nn.Parameter(t.zeros(36,64).normal_(std=.02))
        if mode=="gru":self.body=nn.GRU(64,80,num_layers=3,batch_first=True);self.gruout=nn.Linear(80,64)
        else:self.body=nn.Sequential(coupled.Block(),coupled.Block(),coupled.Block(),nn.LayerNorm(64))
        if mode=="frozen":self.requires_grad_(False)
        self.ids=nn.Parameter(t.randn(16,64)*.03)
        self.mechanism=nn.Sequential(nn.Linear(30,64),nn.SiLU(),nn.LayerNorm(64))
        self.kv=nn.Linear(64,128)
        self.local=nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,4))
        self.message=nn.Linear(6,16)
        self.update=nn.Sequential(nn.Linear(64*3+16,96),nn.SiLU(),nn.LayerNorm(96),nn.Linear(96,64))
        self.mix=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,6*K))
        self.estimate=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,96),nn.SiLU(),nn.Linear(96,6*K*2))
        self.register_buffer("active",t.tensor(active()))
        self.register_buffer("gap",t.tensor(GAP))
        nd,w=np.polynomial.hermite.hermgauss(7)
        self.register_buffer("nodes",t.tensor(nd*np.sqrt(2.),dtype=t.float32))
        self.register_buffer("quad",t.tensor(w/np.sqrt(np.pi),dtype=t.float32))
        self.register_buffer("stream",t.arange(6)==5)
    def forward(self,token,meta,local):
        # No hidden labels, future task, branch costs or true disturbance in this call.
        n=len(token);val=self.embed(token)+self.time
        if self.mode=="gru":hist=self.gruout(self.body(val)[0])
        else:hist=self.body(val)
        summary=local.mean(2)
        q=self.mechanism(t.cat([meta,summary],-1))+self.ids
        if self.mode=="reverse":local=local.flip(2)
        if self.mode=="plain":local=summary[:,:,None].expand(-1,-1,36,-1)
        k,v=self.kv(hist).view(n,36,2,4,16).permute(2,0,3,1,4).unbind(0)
        dot=t.matmul(q.view(n,16,4,16).transpose(1,2),k.transpose(-1,-2))*.25
        att=(dot+self.local(local).permute(0,3,1,2)).softmax(-1)
        read=t.matmul(att,v).transpose(1,2).flatten(2)
        signed=self.message((att.mean(1)[...,None]*local).sum(2))
        h=q+self.update(t.cat([q,read,hist[:,-1,None].expand(-1,16,-1),signed],-1))
        a=self.mix(t.cat([h.mean(1),hist[:,-1]],1)).view(n,6,K)
        mask=self.stream[None,:]!=(token[:,-1,-1]>.5)[:,None]
        logits=a.masked_fill(mask[...,None],-1.e6)
        mass=logits.flatten(1).log_softmax(-1).view(n,6,K)
        # Continuous coordinates have a gap for the load jump and nonzero drift modes.
        # Never use a continuous density to score a coordinate that is structurally absent.
        mu0=natural(meta[:,:,0].clamp(-.97,.97),self.gap)
        dev0=meta[:,:,1].exp().clamp(.035,.65)
        a0,b0=self.estimate(h).view(n,16,6,K,2).permute(4,0,2,3,1).unbind(0)
        width=(dev0/(1-meta[:,:,0].square()).clamp_min(.24)).clamp(.065,.95)
        mu=mu0[:,None,None]+(2*width[:,None,None]+.35)*a0.tanh()
        logstd=(width.log()[:,None,None]+2.25*b0.tanh()).clamp(-3.65,.85)
        return mass,mu,logstd

    def moments(self,law):
        mass,mu,logs=law
        # E sign under each Gaussian is analytic. Quadrature only for the smooth tanh.
        std=logs.exp()
        signed=t.erf(mu/(math.sqrt(2.)*std))
        m=((mu[...,None]+std[...,None]*self.nodes).tanh()*self.quad).sum(-1)
        loc=self.active[None,:,None]*(self.gap*signed+(1-self.gap)*m)
        return (mass.exp()[...,None]*loc).sum((1,2))
    def nll(self,law,label,family):
        mass,mu,logs=law
        ix=t.arange(len(family),device=family.device)
        loc,sd=mu[ix,family],logs[ix,family]
        v=natural(label,self.gap)[:,None]
        # Parameter-independent transform constants are excluded from the conditional training loss.
        z=((v-loc)*(-sd).exp()).square()*.5+sd
        mask=self.active[family][:,None]
        value=(z*mask).sum(-1)
        label_log=t.logsumexp(mass[ix,family],-1)
        fit=-t.logsumexp(mass[ix,family]-value,-1)
        nll=(fit-label_log.neg())/mask.sum(-1).squeeze(-1)
        return nll.mean()-.22*label_log.mean()

def prepare_row(i):
    tag="fit"
    f=data.data_path(tag,i);g=inv.path(tag,i)
    raw=data.readpath(f)
    with np.load(feat.path(tag,i)) as a,np.load(tangent.path(i)) as q,np.load(g) as z:
        np.testing.assert_array_equal(a["sig"],[*feat.signature(),sha(f),sha(g)])
        np.testing.assert_array_equal(q["sig"],[*tangent.sig(),sha(g),sha(f)])
        truth=raw["y"].reshape(-1,25,14)[:,tangent.PLANS][:,:,tangent.COLUMNS]/np.array(tangent.SCALE)
        return a["token"],a["meta"],a["local"],raw["z"].reshape(-1,16),raw["case"].reshape(-1),z["z8"],q["y"],q["jac"],truth

def pack(device,quick=False):
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(prepare_row,[0] if quick else range(0,b.SPLITS["fit"][1],32)))
    vals=[]
    for i,arr in enumerate(zip(*rows)):
        x=np.concatenate(arr)
        vals.append(t.as_tensor(x,device=device,dtype=t.long if i==4 else t.float32))
    return vals

def objective(net,batch):
    token,meta,local,label,family,anchor,base,jac,truth=batch
    law=net(token,meta,local)
    latent=net.moments(law)
    loss=net.nll(law,label,family)
    # Local physical gradient for training; exact nonlinear replay required at evaluation.
    y=base+((latent-anchor)[:, :,None,None]*jac).sum(1)
    e=y-truth
    h=lambda x:F.smooth_l1_loss(x,t.zeros_like(x),beta=.1)
    loss=loss+.12*h(e)+.18*h(latent-label)
    diff=e-e[:,:1]
    if net.mode not in ("plain","query"):
        loss=loss+.7*h(diff)
    if net.mode not in ("plain","query","effect"):
        loss=loss+.45*h(diff[::2]-diff[1::2])
    if net.mode in ("joint","reverse","gru","frozen"):
        # Use the same four nonnegative violation terms in predicted and training costs.
        def price(metrics):
            delta=metrics-metrics[:,:1]
            return delta[:,:,0]+.6*delta[:,:,1:5].relu().sum(-1)
        val=price(truth)
        choice=(-price(y)/.045).softmax(-1)
        loss=loss+.40*((val-val.amin(-1,keepdim=True))*choice).sum(-1).mean()
    return loss

def target(mode,seed):return ROOT/f"{mode}_{seed}.pt"
def persist(f,z):
    part=f.with_suffix(".part")
    t.save(z,part);part.replace(f)
def frozen(mode,seed,device="cuda"):
    obj=t.load(target(mode,seed),map_location=device,weights_only=True)
    check(obj["sig"]==signature() and obj["mode"]==mode and obj["seed"]==seed and obj["step"]==STEPS,"weights")
    m=Posterior(mode).to(device);m.load_state_dict(obj["model"])
    return m.eval()
def bootstrap(device="cuda"):
    setup(4101);verify()
    vals=pack(device,True)
    for mode in MODES:
        setup(4101);model=Posterior(mode).to(device)
        loss=objective(model,vals);loss.backward()
        check(t.isfinite(loss).item() and model.estimate[-1].weight.grad.abs().sum()>0,"gradient")
        with t.no_grad():
            inputs=vals[:3];pred=model(*inputs)
            m=model.moments(pred)
            t.testing.assert_close(pred[0].exp().sum((1,2)),t.ones(len(m),device=device),rtol=1.e-5,atol=1e-6)
            check(m.abs().max()<=1.00001,"box")
            altered=[x.clone() for x in vals]
            for k in (3,5,6,7,8):altered[k].fill_(float("nan"))
            t.testing.assert_close(model(*altered[:3]),pred,atol=0,rtol=0)
            print("smoke",mode,float(loss),sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
def train(seed,modes):
    verify();setup(seed);check(seed in data.SEEDS,"training seed")
    stamp=signature()
    batches=pack("cuda")
    check(len(batches[0])==65536,"parents")
    for mode in modes:
        f=target(mode,seed)
        if f.exists():
            frozen(mode,seed);print("already trained",mode,seed);continue
        begin=time.monotonic();setup(seed)
        net=Posterior(mode).cuda()
        opt=t.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00045,weight_decay=.01,fused=True)
        gen=t.Generator(device="cuda").manual_seed(seed+972)
        start=0;hist=[]
        partial=f.with_suffix(".resume")
        if partial.exists():
            v=t.load(partial,map_location="cuda",weights_only=True)
            check(v["sig"]==stamp and v["mode"]==mode and v["seed"]==seed,"stale resume")
            net.load_state_dict(v["model"]);opt.load_state_dict(v["opt"])
            gen.set_state(v["rng"].cpu());start=v["step"];hist=v["hist"]
        recent=[]
        for j in range(start,STEPS):
            # Select a probe/pair, never split the two matched counterfactual mechanisms.
            pairs=t.randint(len(batches[0])//2,(BATCH,),device="cuda",generator=gen)
            ix=(2*pairs[:,None]+t.arange(2,device="cuda")).flatten()
            rate=.00045*min(1.,(j+1)/80.)*(.1+.9*.5*(1.+math.cos(math.pi*j/STEPS)))
            opt.param_groups[0]["lr"]=rate
            loss=objective(net,[v[ix] for v in batches])
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();recent.append(t.stack([loss.detach(),grad.detach()]))
            if (j+1)%128==0:
                check(signature()==stamp,"code changed")
                report=t.stack(recent);recent=[]
                check(bool(t.isfinite(report).all()),"nonfinite")
                hist.append([j+1,*report.mean(0).tolist(),float(report[:,1].amax())])
                print(mode,seed,hist[-1],round(time.monotonic()-begin,1),t.cuda.max_memory_allocated()//2**20,flush=True)
                obj=dict(seed=seed,mode=mode,step=j+1,sig=stamp,model=net.state_dict(),hist=hist)
                if j+1==STEPS:
                    persist(f,obj);frozen(mode,seed)
                    if partial.exists():partial.unlink()
                else:persist(partial,dict(**obj,opt=opt.state_dict(),rng=gen.get_state()))
        print("finished",mode,seed,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="check":bootstrap()
    else:train(int(sys.argv[1]),sys.argv[2:] or MODES)
