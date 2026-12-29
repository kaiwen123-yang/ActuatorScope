"""Short or complete post-probe histories. No real force sensor access in the development controllers."""
from mx_touch import *
from mx_train import setup
from torch import nn
import torch
from time import perf_counter

SEEDS=(39281,39282,39283)
KINDS=("plain","compensated")
ITERS=1280
BS=512

def features(d):
    x=d["x"].astype("f")
    q=np.repeat(d["q0"][:,None],3,axis=1)
    f=np.stack([projection(x,stop=n)for n in range(1,19)],axis=2)
    return dict(x=x.reshape(-1,18,28),q=q.reshape(-1,6).astype("f"),a=(f.reshape(-1,18).astype("f")-900.)/400.)

def tensor(b,device="cuda"):
    return {k:torch.as_tensor(v,device=device) for k,v in b.items()}

class Scale(nn.Module):
    def __init__(self,kind,stats=None):
        super().__init__()
        self.kind=kind
        for key,n in (("x",28),("q",6)):
            if stats is not None:a=stats[key].reshape(-1,n)
            self.register_buffer("offset"+key,a.mean(0) if stats is not None else torch.zeros(n))
            self.register_buffer("scale"+key,a.std(0).clamp(min=.00001) if stats is not None else torch.ones(n))
        self.cond=nn.Linear(6,48)
        self.obs=nn.GRU(29,48,batch_first=True)
        self.read=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,d):
        x=((d["x"]-self.offsetx)/self.scalex).clamp(-8.,8.)
        q=(d["q"]-self.offsetq)/self.scaleq
        a=d["a"]
        if self.kind=="plain":
            x=torch.cat([x[:,:,:18],torch.zeros_like(x[:,:,18:])],2)
            a=torch.zeros_like(a)
        h=self.obs(torch.cat([x,a[:,:,None]],2),self.cond(q)[None])[0]
        return a+self.read(h).squeeze(2)

def fit(k,s,out):
    setup(s)
    data=read_samples("fit")
    b=tensor(features(data))
    label=torch.tensor(np.repeat((data['k']-900.)/400.,3),device="cuda",dtype=torch.float32)
    m=Scale(k,b).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.0005,capturable=True,fused=True)
    rows=torch.tensor(np.random.default_rng(s).integers(len(label),size=(ITERS,BS)),device="cuda")
    ix=torch.empty_like(rows[0])
    def update():
        opt.zero_grad(set_to_none=True)
        h=m({a:v[ix] for a,v in b.items()})
        loss=.3*(h[:,5]-label[ix]).square().mean()+.7*(h[:,17]-label[ix]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
        opt.step()
        return loss.detach()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    g=torch.cuda.CUDAGraph();trace=[]
    with torch.cuda.stream(stream):
        for j in range(4):ix.copy_(rows[j]);trace.append(update())
        with torch.cuda.graph(g,stream=stream):value=update()
        for j in range(4,ITERS):
            ix.copy_(rows[j]);g.replay();trace.append(value.clone())
    torch.cuda.current_stream().wait_stream(stream)
    hist=torch.stack(trace).cpu().numpy()
    assert np.isfinite(hist).all() and {int(t["step"].item())for t in opt.state.values()}=={ITERS}
    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),kind=k,seed=s),out/"cal.pt")
    save(out/"history.npz",loss=hist)
    result(dict(kind=k,seed=s,first=float(hist[:4].mean()),last=float(hist[-32:].mean()),updates=ITERS))

@torch.no_grad()
def estimate(d,netdir):
    setup(SEEDS[0])
    feat=features(d);b=tensor(feat)
    values=dict(projection=np.stack((d["initial"],d["estimate"]),2))
    for kind in KINDS:
        sols=[]
        for seed in SEEDS:
            path=netdir(kind,seed)
            ck=torch.load(path/"cal.pt",map_location="cpu",weights_only=True)
            assert ck["seed"]==seed and ck["kind"]==kind
            m=Scale(kind);m.load_state_dict(ck["model"]);m.cuda().eval()
            out=m(b)
            crop=m(dict(x=b["x"][:,:6],q=b["q"],a=b["a"][:,:6]))
            torch.testing.assert_close(crop[:,-1],out[:,5],rtol=1.e-5,atol=1.e-5)
            est=out[:,[5,17]].reshape(-1,3,2).cpu().numpy()*400.+900.
            assert np.isfinite(est).all()
            # After exactly 250ms the pulse has had no effect. Enforce one bitwise common estimate.
            np.testing.assert_allclose(est[:,:,0],np.repeat(est[:,0:1,0],3,axis=1),atol=.002,rtol=1.e-6)
            est[:,:,0]=est[:,0:1,0]
            sols.append(est)
        values[kind]=np.clip(np.mean(sols,0),450.,1450.)
    return values

def summarize(out):
    rows=[]
    for scope in ("select","fresh"):
        d=read_samples(scope)
        ans=estimate(d,lambda k,s:dep(f"{k}_{s}"))
        save(out/(scope+".npz"),**ans)
        for name,v in ans.items():
            for i in range(3):
                e=abs(v[:,i]-d["k"][:,None])
                rows.append(dict(scope=scope,model=name,prep=PREPS[i],trials=len(e),
                       early_mae=e[:,0].mean(),mae=e[:,1].mean(),p95=np.percentile(e[:,1],95),
                       bias=(v[:,i,1]-d["k"]).mean()))
    export(out/"stiffness.csv",rows)
    result(dict(seeds=list(SEEDS),updates=6*ITERS,cases=len(rows)))

def plan():
    verify_graph("touch",True)
    files=FILES+("mx_touch.py","mx_train.py","mx_pack.py","mx_linear.py","mx_belief.py","mx_roll.py",
                 DIR/"touch/summary/done.json")
    jobs={f"{k}_{s}":Task("mx_calibrate.py",(k,s),files=files,gpu=3500)for k in KINDS for s in SEEDS}
    jobs["summary"]=Task("mx_calibrate.py",("summary",),tuple(jobs),gpu=3100)
    return jobs

if __name__=="__main__":
    p=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(p)
    else:fit(sys.argv[1],int(sys.argv[2]),p)
