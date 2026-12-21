"""E9. Differentiable event/port weighting, paired ordinary context and random ablations."""
from common import *
import torch as t
from torch import nn
from itertools import product
import faults as f
import coupled as c
import mechanics as m
import sys

ROOT=RUN/"er/gates"
ROOT.mkdir(exist_ok=True,parents=True)
MODES=("ordinary","weighted","random","weighted_random","reverse","only")
EVAL=tuple(product(("nominal","load"),f.TAGS))
def signature():
    return [sha(Path(k)) for k in (__file__,f.__file__,c.__file__,m.__file__)]+[sha(f.ROOT/(k+".npz")) for k in f.JOBS]

def solve(J,e,w):
    """Two-dimensional weighted ridge estimate. e,w have shape (batch,time,port)."""
    a,b=J.unbind(-1)
    total=lambda x:(x*w).sum((1,2))
    aa=total(a*a)+4;bb=total(b*b)+4;ab=total(a*b)
    ae=total(a*e);be=total(b*e)
    det=(aa*bb-ab.square()).clamp_min(1.e-8)
    return t.stack([(bb*ae-ab*be)/det,(aa*be-ab*ae)/det],1)

def innovation(J,e,d):
    return e-(J*d[:,None,None,:]).sum(-1)

def feature(p,hist,obs,nominal,J):
    e=(obs-nominal)/hist.new_tensor([.001,.025])
    start=solve(J,e,t.ones_like(e))
    err=innovation(J,e,start)
    parts=[hist[:,:,None],obs,e,err,err.abs(),J.flatten(2),start[:,None,:].expand(-1,24,-1),
           p[:,None].expand(-1,24,-1)]
    return t.cat(parts,2),e,start

def fetch(tag,mode,stats=None):
    with np.load(f.ROOT/f"{tag}.npz") as a:
        check(np.array_equal(a["sig"],f.code()),"generation")
        d={k:t.as_tensor(a[k],device="cuda",dtype=t.float32) for k in ("p","hist","plan","y","latent","J","base",mode)}
    token,e,first=feature(d["p"],d["hist"],d[mode],d["base"],d["J"])
    if stats is None:
        check(tag=="fit" and mode=="fit","fit only")
        stats=token.mean((0,1)),token.std((0,1)).clamp_min(1.e-5)
    d["x"]=((token-stats[0])/stats[1]).clamp(-10,10)
    d["e"]=e;d["start"]=first
    d["target"]=m.outcome(d["y"],d["plan"][:,0])
    return d,stats

class PortGate(nn.Module):
    def __init__(self,mode):
        super().__init__()
        check(mode in MODES,"mode")
        self.mode=mode
        self.embed=nn.Linear(26,c.WIDTH)
        self.time=nn.Parameter(.01*t.randn(24,c.WIDTH))
        self.trunk=nn.Sequential(c.Block(),c.Block(),c.Block(),nn.LayerNorm(c.WIDTH))
        if mode in ("random","weighted_random"):
            self.embed.requires_grad_(False);self.time.requires_grad_(False);self.trunk.requires_grad_(False)
        self.scores=nn.Linear(c.WIDTH,2)
        self.head=nn.Sequential(nn.LayerNorm(c.WIDTH*4),nn.Linear(c.WIDTH*4,96),nn.SiLU(),nn.Linear(96,2))
        for layer in (self.scores,self.head[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.register_buffer("bounds",t.tensor([.45,.8]))
        if mode=="only":self.head.requires_grad_(False)

    def forward(self,x,J,e,return_weights=False):
        h=self.trunk(self.embed(x)+self.time)
        w=2*self.scores(h).sigmoid()
        pooled=((w/w.sum(1,keepdim=True).clamp_min(1.e-6)).transpose(1,2)@h).flatten(1)
        d=self.head(t.cat([h.mean(1),h[:,-1],pooled],1))
        physical=w
        if self.mode in ("ordinary","random"):physical=t.ones_like(w)
        if self.mode=="reverse":physical=w.flip(1)
        params=solve(J,e,physical)
        if self.mode!="only":params=params+.35*self.bounds*t.tanh(d)
        params=params.clamp(-self.bounds,self.bounds)
        if return_weights:return params,w
        return params

def irls(J,e):
    x=solve(J,e,t.ones_like(e))
    for _ in range(3):x=solve(J,e,1/(1+(innovation(J,e,x)/1.5)**2))
    return x.clamp(-e.new_tensor([.45,.8]),e.new_tensor([.45,.8]))

def stats(pred,b):
    z,_=m.branch(b["p"],pred,b["hist"],b["plan"])
    y=m.outcome(z,b["plan"][:,0])
    return m.evaluate(z,b["y"],y,b["target"],pred,b["latent"]).cpu().numpy().astype(float)

@t.inference_mode()
def evaluate(net,data,baseline=False):
    metrics={};wstats={}
    for tag,mode in EVAL:
        key=tag+"_"+mode
        b=data[key]
        pred=[];weights=[]
        for x,j,e in zip(b["x"].split(512),b["J"].split(512),b["e"].split(512)):
            a,w=net(x,j,e,True);pred.append(a);weights.append(w)
        metrics[key]=stats(t.cat(pred),b)
        if baseline:metrics[key+"_robust"]=stats(irls(b["J"],b["e"]),b)
        if mode!="clean":
            # The corruption mask is computed only for post-hoc evaluation.
            mask=b[mode]!=data[tag+"_clean"]["clean"]
            w=t.cat(weights)
            wstats[key]=[w[mask].mean().item(),w[~mask].mean().item()]
    return metrics,wstats

def check_equations(a):
    J=a["J"][:8].double();e=a["e"][:8].double()
    w=t.ones_like(e,requires_grad=True)
    mat=J.flatten(1,2)
    true=t.linalg.solve(mat.transpose(1,2)@mat+4*t.eye(2,device=e.device),mat.transpose(1,2)@e.flatten(1)[:,:,None])
    t.testing.assert_close(true.squeeze(-1),solve(J,e,w),atol=1.e-8,rtol=1.e-8)
    check(t.autograd.gradcheck(lambda u:solve(J,e,u),(w,),fast_mode=True),"implicit solve")
    j=a["J"][:32];x=a["x"][:32];r=a["e"][:32]
    baseline=a["start"][:32].clamp(-x.new_tensor([.45,.8]),x.new_tensor([.45,.8]))
    for mode in MODES:
        model=PortGate(mode).cuda()
        t.testing.assert_close(model(x,j,r),baseline)
    print("unit weights, derivatives, six identical starts verified",flush=True)

def train(seed,modes,smoke):
    verify();c.setup(seed)
    a,normal=fetch("fit","fit")
    if smoke:check_equations(a)
    values={k+"_"+v:fetch(k,v,normal)[0] for k,v in EVAL}
    src=[a[k] for k in ("x","J","e","p","hist","plan","y","target")]
    code=signature()
    for mode in modes:
        c.setup(seed)
        fpath=ROOT/f"{mode}_{seed}.pt"
        receipt=fpath.with_suffix(".json")
        sig=dict(code=code,mode=mode,seed=seed,steps=c.STEPS,batch=c.BATCH)
        if receipt.exists() and not smoke:
            rec=json.loads(receipt.read_text())
            check(rec["sig"]==sig and rec["weight"]==sha(fpath) and rec["rows"]==sha(fpath.with_suffix(".npz")),"checkpoint")
            continue
        net=PortGate(mode).cuda()
        opt=t.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00065,weight_decay=.01,fused=True)
        gen=t.Generator(device="cuda").manual_seed(seed+910)
        draws=t.randint(len(a["p"]),(c.STEPS,c.BATCH),device="cuda",generator=gen)
        start=0
        ck=fpath.with_suffix(".resume")
        if ck.exists() and not smoke:
            obj=t.load(ck,map_location="cuda",weights_only=True)
            check(obj["sig"]==sig,"resume")
            net.load_state_dict(obj["model"]);opt.load_state_dict(obj["optimizer"]);start=obj["step"]
        for j in range(start,5 if smoke else c.STEPS):
            opt.zero_grad(set_to_none=True)
            loss=c.objective(net,*(v[draws[j]] for v in src))
            loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if smoke or (j+1)%96==0:
                check(t.isfinite(norm).item() and t.isfinite(loss).item(),"gradient")
                if not smoke:c.persist(ck,dict(model=net.state_dict(),optimizer=opt.state_dict(),sig=sig,step=j+1))
                print(seed,mode,j+1,float(loss.detach()),flush=True)
        results,w=evaluate(net.eval(),values,mode=="ordinary")
        check(all(np.isfinite(v).all() and v.shape==(4096,13) for v in results.values()),"scores")
        if not smoke:
            c.persist(fpath,dict(model=net.state_dict(),sig=sig,scale=normal))
            save(fpath.with_suffix(".npz"),**results)
            write(receipt,dict(sig=sig,weight=sha(fpath),rows=sha(fpath.with_suffix(".npz")),weights=w))
        print("verified",seed,mode,t.cuda.max_memory_allocated()//2**20,flush=True)

def score():
    code=signature()
    allrows={};wts={}
    for mode,seed in product(MODES,SEEDS):
        stem=ROOT/f"{mode}_{seed}.json"
        rec=json.loads(stem.read_text())
        check(rec["sig"]==dict(code=code,mode=mode,seed=seed,steps=c.STEPS,batch=c.BATCH)
             and rec["weight"]==sha(stem.with_suffix(".pt")) and rec["rows"]==sha(stem.with_suffix(".npz")),"receipt")
        with np.load(stem.with_suffix(".npz")) as a:
            for k in a.files:
                allrows.setdefault((k.removesuffix("_robust"),"robust" if k.endswith("_robust") else mode),[]).append(a[k])
        for k,w in rec["weights"].items():wts.setdefault((k,mode),[]).append(w)
    output={}
    for tag,mode in EVAL:
        key=tag+"_"+mode
        x={k:np.stack(allrows[key,k]) for k in (*MODES,"robust")}
        output[key]=dict(table={k:m.summarize(v) for k,v in x.items()},
           pairs={k:c.compare(x["weighted"],v) for k,v in x.items() if k!="weighted"},
           weights={k:np.mean(wts[key,k],0).tolist() for k in MODES} if mode!="clean" else {})
    report("e9",results=output,scenarios=f.JOBS,seeds=SEEDS,columns=m.COLUMNS,models=18)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":score()
    elif len(sys.argv)>2 and sys.argv[2]=="smoke":train(int(sys.argv[1]),["weighted"],True)
    else:train(int(sys.argv[1]),MODES[int(sys.argv[2])::2],False)
