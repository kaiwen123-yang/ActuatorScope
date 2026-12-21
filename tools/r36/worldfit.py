"""AS-R36B trained readout over independent full trajectories, simulated three-action test."""
from common import *
from pilot import Layer,WIDTH,seed_all
from worlds import N
import torch as th
from torch import nn
from torch.nn import functional as F
from functools import lru_cache
import sys

VARIANTS=("plain","signed","scrambled","signed_pair")
STEPS=1024
BATCH=512
def load(ds,stats=None):
    blob=th.load(DATA/"bank"/(ds+".pt"),map_location="cpu",weights_only=True)
    check(blob["sig"]["code"]==sha(Path(__file__).with_name("worlds.py")),"bank")
    check(blob["sig"]["source"]==sha(DATA/(ds+".npz")),"source")
    x,w,err,msg,values,y=[v.cuda() for v in blob["pack"]]
    par=blob["par"].cuda()
    check(w.shape==(len(x),N) and values.shape==(len(x),N,3,3),"bank shape")
    if stats is None:
        stats=(x.square().mean((0,1)).sqrt().clamp_min(1e-5),par.mean(0),par.std(0).clamp_min(1e-6))
    # Shared features may not inspect outcomes of actual but unexecuted commands.
    hist=(x/stats[0]).clamp(-8,8)
    ev=err.transpose(1,2).flatten(2).asinh()
    return (hist,w,ev,msg,values,y),((par-stats[1])/stats[2]),stats

class BankNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.input=nn.Linear(7,WIDTH)
        self.pos=nn.Parameter(.01*th.randn(12,WIDTH))
        self.blocks=nn.Sequential(Layer(),Layer(),Layer(),nn.LayerNorm(WIDTH))
        self.writer=nn.Sequential(nn.Linear(3*WIDTH,WIDTH),nn.Tanh())
        self.trunk=nn.Sequential(nn.Linear(WIDTH*2,128),nn.SiLU(),nn.Linear(128,64))
        self.world=nn.Sequential(nn.Linear(22+15,96),nn.SiLU(),nn.Linear(96,64))
        self.beta=nn.Parameter(th.tensor(.0))

    def forward(self,x,w,ev,msg,par):
        h=self.blocks(self.input(x)+self.pos)
        if self.kind=="plain":msg=th.ones_like(msg)/11
        if self.kind=="scrambled":msg=msg.flip(1)
        memory=th.bmm(msg.transpose(1,2),h[:,1:]).flatten(1)
        key=self.trunk(th.cat([h[:,-1],self.writer(memory)],-1))
        value=self.world(th.cat([ev,par[None].expand(len(x),-1,-1)],2))
        logits=(value*key[:,None]).sum(-1).float()/8
        return (w.clamp_min(1.e-20).log()*(.1+.9*self.beta.sigmoid())+logits).softmax(1)

def price(v):
    return v[...,0]+2*v[...,1]+2*v[...,2]

def infer(w,v):
    return (w[:,:,None,None]*v).sum(1)

def fit(net,rows,par,s):
    opt=th.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.01,fused=True)
    rng=th.Generator(device="cuda").manual_seed(s+9)
    mins=[];scale=th.tensor([12.,.3,.2],device="cuda")
    for step in range(STEPS):
        ix=th.randint(len(rows[0]),(BATCH,),device="cuda",generator=rng)
        x,w,e,m,v,y=(a[ix] for a in rows)
        with th.autocast('cuda',dtype=th.bfloat16):th.set_float32_matmul_precision("highest")
        p=net(x,w,e,m,par)
        hat=infer(p,v)
        loss=F.smooth_l1_loss((hat-y)/scale,th.zeros_like(y),beta=.3)
        if net.kind=="signed_pair":
            a=price(hat);b=price(y)
            margin=(a-a[:,:1])-(b-b[:,:1])
            loss=loss+.4*margin.asinh().abs().mean()+.12*((-a).softmax(1)*(b-b.amin(1,keepdim=True)).log1p()).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        th.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        mins.append(loss.detach())
        if (step+1)%256==0:
            v=th.stack(mins[-256:])
            check(th.isfinite(v).all().item(),"non-finite fit")
            print(net.kind,s,step+1,v.mean().item(),flush=True)
    return float(th.stack(mins[-128:]).mean())

@th.inference_mode()
def evaluate(net,rows,par):
    x,w,e,m,v,y=rows
    if net=="prior":p=w
    elif net=="uniform":p=th.ones_like(w)/N
    else:
        p=net(x,w,e,m,par)
        # Paired permutation of world order must produce the corresponding probabilities.
        order=th.arange(N-1,-1,-1,device="cuda")
        p2=net(x,w[:,order],e[:,order],m,par[order])
        th.testing.assert_close(p[:,order],p2,atol=2.e-5,rtol=2.e-4)
        th.testing.assert_close(p[:32],net(x[:32],w[:32],e[:32],m[:32],par),atol=2.e-5,rtol=2.e-4)
    pred=infer(p,v);a=price(pred);b=price(y)
    take=a.argmin(1);r=th.arange(len(a),device="cuda")
    real=b[r,take];best=b.amin(1)
    gain=b[:,0]-real;under=y[r,take,2]-pred[r,take,2]
    output=th.stack([(pred[:,:,0]-y[:,:,0]).abs().mean(1),
        (pred[:,:,1]-y[:,:,1]).abs().mean(1),(pred[:,:,2]-y[:,:,2]).abs().mean(1),
        ((a[:,1:]-a[:,:1])-(b[:,1:]-b[:,:1])).abs().mean(1),
        real-best,gain,under,(gain< -1.).float(),(under>.10).float(),1./p.square().sum(1)],1)
    check(th.isfinite(output).all().item(),"invalid scores")
    return output.cpu().numpy().astype(float)

def main(seed):
    verify();seed_all(seed);th.set_num_threads(1);th.set_float32_matmul_precision("highest")
    th.cuda.set_per_process_memory_fraction(.28)
    rows,par,stats=load("S")
    tests={k:load(k,stats)[:2] for k in ("dev","shift")}
    folder=RUN/"models"/"physical3";folder.mkdir(exist_ok=True)
    for kind in ("uniform","prior",*VARIANTS):
        f=folder/f"{seed}_{kind}.npz"
        sig=sha(Path(__file__))+sha(Path(__file__).with_name('worlds.py'))
        if f.exists():
            check(np.load(f)["sig"].item()==sig,"stale");continue
        if kind in VARIANTS:
            seed_all(seed)
            net=BankNet(kind).cuda()
            loss=fit(net,rows,par,seed)
            checkpt=f.with_suffix(".pt")
            th.save(dict(net=net.state_dict(),seed=seed,loss=loss),checkpt)
            net.load_state_dict(th.load(checkpt,weights_only=True)["net"])
            net.eval()
        else: net=kind
        results={k:evaluate(net,*test) for k,test in tests.items()}
        save(f,**results,sig=np.array(sig))
        print("SCORED",kind,seed,results["shift"].mean(0),flush=True)
    print("GPU MiB",th.cuda.max_memory_allocated()/2**20)

def score():
    cols=["track_RMS_mae_mrad","peak_i_mae_A","peak_shaft_mae_Nm","price_effect_mae","regret","net_gain","chosen_shaft_under_Nm","harm_gt1","shaft_under_gt0p1","ess"]
    out={}
    for split in ("dev","shift"):
        out[split]={};arms={}
        for kind in ("uniform","prior",*VARIANTS):
            packs=[np.load(RUN/"models/physical3"/f"{s}_{kind}.npz") for s in SEEDS]
            check(all(p["sig"].item()==sha(Path(__file__))+sha(Path(__file__).with_name('worlds.py')) for p in packs),"signature")
            v=np.stack([p[split] for p in packs])
            check(v.shape==(3,2048,len(cols)),"dimensions")
            arms[kind]=v
            out[split][kind]=dict(zip(cols,v.mean((0,1)).tolist()))
            out[split][kind]["tail_mean_regret"]=float(np.sort(v[:,:,4].mean(0))[-103:].mean())
        for a,b in [("plain","signed"),("signed","signed_pair"),("prior","signed_pair"),("scrambled","signed")]:
            d=arms[b][:,:,4]-arms[a][:,:,4]
            rng=np.random.default_rng(362014)
            samples=np.concatenate([d.mean(0)[rng.integers(2048,size=(200,2048))].mean(1) for _ in range(50)])
            out[split][b+"_minus_"+a]=dict(regret_diff=float(d.mean()),interval=np.quantile(samples,[.025,.975]).tolist(),seeds=d.mean(1).tolist())
    report("physical",results=out,parents_per_split=2048,training_parents=12288,worlds=N,updates=STEPS)
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:main(int(sys.argv[1]))
