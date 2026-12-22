"""ABC1. Finite-support physical posterior and paired mechanism/action supervision."""
from common import *
import abc_plant as p, abc_info as inf, abc_probe as probe
import torch as t
from torch import nn
from torch.nn import functional as F
import coupled as c
import sys

DIR=p.BASE/"nets"
DIR.mkdir(exist_ok=True)
MODES=("plain","gate","signed","effect","cross","joint","reverse","random")
BATCH=192
STEPS=768
def sources():
    return [sha(Path(m.__file__)) for m in (p,inf,probe,c)]+[sha(Path(__file__)),sha(TOP/"experiments/r36/abc_train_plan.md")]

def prepared(tag,device):
    # Teacher responses are only used by the training channel and objective below.
    z=p.load(tag,["command","refh","lowh","lowy","refy","task"])
    values=[]
    for path in p.blocks(tag):
        with np.load(probe.path(path)) as f:
            check(np.array_equal(f["sig"],probe.sig(path)),"query identity")
            values.append(f["probe"])
    pack=[z["command"][:,:24],z["refh"],z["lowh"],np.concatenate(values),
          inf.price(z["lowy"]).mean(-1),inf.price(z["refy"]).mean(-1),z["task"]]
    return [t.as_tensor(x,dtype=t.float32,device=device) for x in pack]

def augmented(data,index,wid,view,noise,mask,bump,scale):
    cmd,raw,low,probe,price,label,task=data
    # Pair before any intervention. Each row has the same sensor realization as its counterpart.
    rival=wid ^ (1<<task[index].long())
    who=t.stack([wid,rival],1)
    ix=index[:,None].expand(-1,2)
    real=raw[ix,who]
    std=scale[view][:,None,None,:]
    y=real+noise[:,None]*std
    # First corrupted tick is never zero. For a stale packet take the last pre-burst value.
    prev=t.gather(y,2,(mask[1]-1).view(-1,1,1,1).expand(-1,2,1,2))
    bad=t.where((view==3)[:,None,None,None],prev,y+std*bump[:,None,None,None])
    y=t.where(mask[0][:,None],bad,y)
    y=t.round(y/scale[4])*scale[4]
    return (cmd[ix].flatten(0,1),low[ix].flatten(0,1),probe[ix].flatten(0,1),y.flatten(0,1),
            std.expand(-1,2,1,2).flatten(0,1).squeeze(1)),price[ix].flatten(0,1),label[ix,who].flatten(0,1),who.flatten()

class Filter(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.token=nn.Linear(13,64)
        self.pos=nn.Parameter(t.randn(24,64)*.01)
        self.blocks=nn.Sequential(c.Block(),c.Block(),c.Block(),nn.LayerNorm(64))
        if mode=="random":self.requires_grad_(False)
        self.event=nn.Linear(64,2)
        self.key=nn.Linear(64,12)
        self.local=nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,12))
        self.context=nn.Linear(64,12)
        self.head=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,1))
        self.register_buffer("counts",t.tensor([.001,.02]))
        self.register_buffer("scales",t.tensor([.06,1.]))
        self.register_buffer("worlds",t.tensor(p.BITS,dtype=t.float32)*2-1)
        self.register_buffer("effect_scale",t.tensor([5.,.3,.25,.2,10.]))
        for layer in [self.event,self.head[-1]]:
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,cmd,bank,probes,y,std):
        n=len(y)
        m=bank.mean(1)
        spread=bank.std(1,correction=0)
        e=(y[:,None]-bank)/(std[:,None,None]**2+self.counts.square()/12).sqrt()
        rho=2*t.log1p(e.square()/3)
        # The fixed virtual perturbation has a common suffix and zero external torque.
        effect=(probes[:,:,2]-probes[:,:,0])/self.effect_scale
        effect=effect-effect.mean(1,keepdim=True)
        src=-rho.sum(-1).cumsum(-1)
        path=src.softmax(1)
        change=t.cat([path[:,:,:1]-1/32,path[:,:,1:]-path[:,:,:-1]],2)
        signed=t.bmm(change.transpose(1,2),effect)[:,:,:2]
        if self.mode=="reverse":signed=signed.flip(1)
        if self.mode in ("plain","gate"):signed=t.zeros_like(signed)
        obs=t.cat([cmd[...,None]/.07,y/self.scales,m/self.scales,spread/self.scales,
                   (y-m)/(spread+std[:,None]),(std[:,None]/self.counts).expand(-1,24,-1),signed],-1)
        h=self.blocks(self.token(obs.clamp(-9,9))+self.pos)
        # Conditional event likelihood correction and a shared cause query across worlds.
        gate=.05+1.9*t.sigmoid(self.event(h))
        if self.mode=="plain":gate=t.ones_like(gate)
        base=-(rho*gate[:,None]).sum((-1,-2))
        raw=t.cat([(e/3).clamp(-5,5),rho.clamp_max(8),self.worlds[None,:,None].expand(n,-1,24,-1),
                   effect[:,:,None].expand(-1,-1,24,-1).clamp(-5,5)],-1)
        key=self.local(raw)
        msg=(key*self.key(h)[:,None]).mean(2)
        corr=self.head(t.cat([msg,self.context(h[:,-1])[:,None].expand(-1,32,-1)],-1)).squeeze(-1)
        return base+6*t.tanh(corr)

def batch(data,gen,device,n):
    r=lambda k:t.randint(k,(n,),generator=gen,device=device)
    ix=r(len(data[0]));wid=r(32);view=r(4)
    start=r(17)+5
    col=r(2)
    ti=t.arange(24,device=device)[None,:,None]-start[:,None,None]
    mask=(ti>=0)&(ti<3)&(col[:,None,None]==t.arange(2,device=device))&(view[:,None,None]>=2)
    noise=t.randn(n,24,2,generator=gen,device=device)
    bump=(2*r(2)-1)*(6+14*t.rand(n,device=device,generator=gen))
    return augmented(data,ix,wid,view,noise,(mask,start),bump,SCALE)

def objective(net,inputs,low,label,who):
    score=net(*inputs)
    mass=score.softmax(1)
    logs=F.cross_entropy(score,who)
    forecast=(mass[:,:,None]*low).sum(1)
    # anchor is the no-change plan, first and second action both zero.
    error=forecast-label
    loss=logs+.06*F.smooth_l1_loss(error,t.zeros_like(error))
    delta=error-error[:,4:5]
    if net.mode in ("effect","cross","joint","reverse","random"):
        loss=loss+.6*F.smooth_l1_loss(delta,t.zeros_like(delta),beta=.15)
    if net.mode in ("cross","joint","reverse","random"):
        loss=loss+.4*F.smooth_l1_loss(delta[::2],delta[1::2],beta=.15)
    if net.mode in ("joint","reverse","random"):
        loss=loss+.45*((-forecast/.18).softmax(1)*(label-label.amin(1,keepdim=True))).sum(1).mean()
    return loss

def init(device,seed):
    global SCALE
    t.set_num_threads(1)
    if str(device)=="cuda":
        t.cuda.set_per_process_memory_fraction(.15)
        t.backends.cuda.matmul.allow_tf32=False
    SCALE=t.tensor(list(inf.CHANNELS.values())+[inf.QUANT.tolist()],device=device)
    t.manual_seed(seed)
def modelpath(seed,mode):return DIR/f"{seed}_{mode}.pt"
def freeze(seed,mode,device="cuda"):
    x=t.load(modelpath(seed,mode),map_location=device,weights_only=True)
    check(x["source"]==sources() and x["seed"]==seed and x["mode"]==mode and x["step"]==STEPS,"weights")
    model=Filter(mode).to(device)
    model.load_state_dict(x["model"])
    return model.eval()
def savepoint(path,state):
    tmp=path.with_suffix(".part");t.save(state,tmp);tmp.replace(path)

def train(seed,modes,smoke=False):
    verify();device="cuda"
    init(device,seed)
    data=prepared("pilot" if smoke else "fit",device)
    for mode in modes:
        check(mode in MODES and seed in SEEDS,"frozen modes")
        f=modelpath(seed,mode)
        if f.exists() and not smoke:
            freeze(seed,mode);print("cached",seed,mode,flush=True);continue
        stamp=sources()
        ck=f.with_suffix(".resume")
        init(device,seed)
        net=Filter(mode).to(device)
        opt=t.optim.AdamW([v for v in net.parameters() if v.requires_grad],lr=.00065,weight_decay=.01,fused=True)
        gen=t.Generator(device=device).manual_seed(seed+171)
        start=0;history=[]
        if ck.exists() and not smoke:
            a=t.load(ck,map_location=device,weights_only=True)
            check(a["source"]==stamp and a["seed"]==seed and a["mode"]==mode,"checkpoint")
            net.load_state_dict(a["model"]);opt.load_state_dict(a["opt"])
            gen.set_state(a["rng"].cpu());start=a["step"];history=a["history"]
        now=time.monotonic()
        for step in range(start,4 if smoke else STEPS):
            args=batch(data,gen,device,32 if smoke else BATCH)
            loss=objective(net,*args)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=t.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if smoke or (step+1)%96==0:
                check(bool(t.isfinite(loss)&t.isfinite(norm)),"optimizer")
                history.append([step+1,loss.item(),norm.item()])
                print(seed,mode,history[-1],round(time.monotonic()-now,2),t.cuda.max_memory_allocated()//2**20,flush=True)
                if not smoke and step+1<STEPS:
                    savepoint(ck,dict(source=stamp,seed=seed,mode=mode,step=step+1,history=history,
                                model=net.state_dict(),rng=gen.get_state(),opt=opt.state_dict()))
        if not smoke:
            check(stamp==sources(),"source drift")
            savepoint(f,dict(source=stamp,seed=seed,mode=mode,step=STEPS,history=history,model=net.state_dict()))
            freeze(seed,mode)
            if ck.exists():ck.unlink()
if __name__=="__main__":
    seed=int(sys.argv[1])
    if "smoke" in sys.argv:train(seed,["joint","random"],True)
    else:train(seed,sys.argv[2:] or MODES)
