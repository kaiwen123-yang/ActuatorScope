"""Causal identification: matched observation network versus localized physics correction."""
from mx_ident import *
import torch
from torch import nn
from mx_train import setup
from mx_flow import write as dump
from time import perf_counter

VARIANTS=("direct","tangent","project","response")
REPEATS=(39101,39102,39103)
STEPS=1536
BATCH=512

def obs(d):
    # No theta, true mass, velocity, time-to-event, or future trajectory in this entry point.
    J=d["gram"]
    vals,V=np.linalg.eigh(J)
    a=np.maximum(vals,0.)
    P=(V*(a/(a+3.))[...,None,:])@np.swapaxes(V,-1,-2)
    scale=np.sqrt(np.diagonal(J,axis1=-1,axis2=-2)+3.)
    corr=J/scale[...,None,:]/scale[...,None]
    g=d["vec"]/scale
    return dict(hist=np.concatenate([d["raw"],d["u"]],-1),fixed=d["q0"],
                geo=np.concatenate([d["z"],d["sd"],d["log"],g,corr.reshape(*g.shape[:-1],169)],-1),
                z=d["z"],projection=P)

def tensor(d,device="cuda"):
    return {k:torch.as_tensor(v.reshape(-1,*v.shape[2:]),dtype=torch.float32,device=device) for k,v in d.items()}

class Encoder(nn.Module):
    def __init__(self,kind,standard=None):
        super().__init__()
        self.kind=kind
        for name,width in (("hist",18),("fixed",6),("geo",221)):
            if standard is None:mu=torch.zeros(width);sd=torch.ones(width)
            else:
                v=standard[name].reshape(-1,width)
                mu=v.mean(0)
                sd=v.std(0,unbiased=False).clamp(min=1.e-7)
            self.register_buffer("m_"+name,mu);self.register_buffer("s_"+name,sd)
        self.inp=nn.Linear(18,64)
        self.enc=nn.GRU(64,64,batch_first=True)
        self.geometric=nn.Sequential(nn.Linear(227,128),nn.SiLU(),nn.Linear(128,64))
        self.action=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,13))
    def forward(self,b):
        norm=lambda k:((b[k]-getattr(self,"m_"+k))/getattr(self,"s_"+k)).clamp(-10,10)
        f=norm("geo")
        if self.kind=="direct":f=f*0.
        ctx=self.geometric(torch.cat([norm("fixed"),f],-1))
        h=self.enc(self.inp(norm("hist")),ctx[None])[0][:,-1]
        delta=self.action(torch.cat((ctx,h),1))
        if self.kind=="direct":return delta
        if self.kind in ("project","response"):
            delta=torch.bmm(b["projection"],delta[:,:,None]).squeeze(-1)
        return b["z"]+delta

def learn(kind,seed,out,pilot=False):
    setup(seed)
    start=perf_counter()
    if pilot:train=load_job(verify(DIR/"ident/fit0"))
    else:train=load_set("fit")
    feature=tensor(obs(train))
    labels=tensor({k:train[k]for k in ("teacher","gram")})
    net=Encoder(kind,feature).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.0003,fused=True,capturable=True)
    n=len(labels["teacher"]);steps=16 if pilot else STEPS
    indices=torch.tensor(np.random.default_rng(seed).integers(n,size=(steps,BATCH)),device="cuda")
    weights=torch.tensor([20.]+[1.]*6+[.1]*6,device="cuda")
    ix=torch.empty_like(indices[0])
    def update():
        opt.zero_grad(set_to_none=True)
        estimate=net({k:v[ix] for k,v in feature.items()})
        err=estimate-labels["teacher"][ix]
        mse=(err.square()*weights).mean()
        penalty=torch.bmm(err[:,None],labels["gram"][ix]@err[:,:,None]).mean()
        loss=mse+(.00005*penalty if kind=="response" else 0.)
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True)
        opt.step()
        return torch.stack((mse.detach(),penalty.detach()))
    g=torch.cuda.CUDAGraph();stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    trace=[]
    with torch.cuda.stream(stream):
        for i in range(4):ix.copy_(indices[i]);trace.append(update())
        with torch.cuda.graph(g,stream=stream):pair=update()
        for i in range(4,steps):
            ix.copy_(indices[i]);g.replay();trace.append(pair.clone())
    torch.cuda.current_stream().wait_stream(stream)
    hist=torch.stack(trace).cpu().numpy()
    assert np.isfinite(hist).all() and {int(x["step"].item()) for x in opt.state.values()}=={steps}
    torch.save(dict(kind=kind,seed=seed,state=net.state_dict(),optim=opt.state_dict(),steps=steps),out/"net.pt")
    save(out/"trace.npz",trace=hist)
    twin=load_net(out,kind,seed)
    with torch.no_grad():
        example={k:v[:32] for k,v in feature.items()}
        net.eval()
        torch.testing.assert_close(net(example),twin(example),rtol=0,atol=0)
    result(dict(kind=kind,seed=seed,n=n,steps=steps,initial=hist[:4].mean(0).tolist(),
        end=hist[-64:].mean(0).tolist(),seconds=perf_counter()-start))

def load_net(folder,kind,seed,device="cuda"):
    ck=torch.load(folder/"net.pt",weights_only=True,map_location="cpu")
    assert ck["seed"]==seed and ck["kind"]==kind
    net=Encoder(kind);net.load_state_dict(ck["state"])
    return net.to(device).eval()

@torch.no_grad()
def infer(d,lookup,device="cuda"):
    features=tensor(obs(d),device)
    out={}
    for kind in VARIANTS:
        preds=[]
        for seed in REPEATS:
            m=load_net(lookup(kind,seed),kind,seed,device)
            y=m(features).clamp(-1,1).cpu().numpy()
            preds.append(y.reshape(d["z"].shape))
        out[kind]=np.mean(preds,0)
    return out

def summarize(out):
    rows=[]
    for mode in ("clean","dev","shift"):
        d=load_set(mode)
        est=infer(d,lambda k,s:dep(f"{k}_{s}"))
        estimates=dict(mask=d["early"],single=d["z"],**est)
        save(out/(mode+".npz"),**estimates)
        for j,prep in enumerate(PREP):
            for name,pred in estimates.items():
                v=pred[:,j]-d["teacher"][:,j]
                rows.append(dict(condition=mode,prep=prep,method=name,n=len(v),
                        mass_mae_g=200*abs(v[:,0]).mean(),kp_pp=18*abs(v[:,1:7]).mean(),damp_pp=30*abs(v[:,7:]).mean(),
                        p95_g=np.percentile(200*abs(v[:,0]),95),rank=d["rank"][:,j].mean(),info=d["info"][:,j].mean()))
    export(out/"encoders.csv",rows)
    result(dict(steps=len(VARIANTS)*len(REPEATS)*STEPS,rows=len(rows)))

def plan():
    verify_graph("ident",True)
    files=ID_FILES+("mx_ident.py","mx_train.py","mx_pack.py","mx_linear.py",
        "mx_roll.py","mx_belief.py",DIR/"ident/summary/done.json")
    jobs={"pilot":Task("mx_encoder.py",("response",REPEATS[0],"pilot"),files=files,gpu=3000)}
    for k,s in __import__("itertools").product(VARIANTS,REPEATS):
        jobs[f"{k}_{s}"]=Task("mx_encoder.py",(k,s,"full"),("pilot",),gpu=4000)
    jobs["summary"]=Task("mx_encoder.py",("summary",),tuple(jobs),gpu=3500)
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:learn(sys.argv[1],int(sys.argv[2]),out,sys.argv[3]=="pilot")
