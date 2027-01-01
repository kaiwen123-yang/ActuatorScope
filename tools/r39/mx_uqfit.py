"""Learn channel-level relative errors from matched choices, including the full rejection population."""
from mx_ukfit import *
from mx_ucnet import TRAIN as PRIOR
MODES=("level","chosen","all_actions")
INIT=(73501,73502,73503)
NSTEP=850
SIMPLE=("positive","magnitude")
LABELS=(*SIMPLE,*MODES)
SOURCE=KFILES+("mx_uqfit.py",TOP/"experiments/r39/uq_risk.md",DIR/"ukfit/summary/done.json")
def samples(d):
    x=d["high"][:,:,6:];y=d["true"][:,:,6:]
    return x[:,0],x[:,1]-x[:,0],y[:,0],y[:,1]-y[:,0]
def inputs(level,delta,k):
    b=np.maximum(abs(level),1.e-5)
    t=delta/b
    if k=="level":delta=delta*0.;t=t*0.
    n=len(b);hot=np.eye(24);axis=hot.reshape(4,6,24).sum(0).T;kind=hot.reshape(4,6,24).sum(1).T
    f=np.concatenate((axis,kind),1)
    local=np.stack([np.log(b),np.arcsinh(delta/.0001),np.arcsinh(t*1000.),np.log1p(abs(t)*1000.),
           np.log1p(abs(delta)*1000.),np.log(b/np.maximum(abs(delta),.00001))],-1)
    # Both supported quantities and both temporal metrics of the same joint.
    cross=local.reshape(n,4,6,6).transpose(0,2,1,3).reshape(n,6,24)
    x=np.concatenate((np.broadcast_to(f,(n,24,10)),local,np.tile(cross,(1,4,1))),-1)
    assert x.shape==(n,24,40)and np.isfinite(x).all()
    return x.astype("f")
class Reader(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Linear(40,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(48,40),nn.SiLU(),nn.Linear(40,5))
    def forward(self,x):
        a=self.enc(x)
        return self.head(torch.cat([a,a.mean(1,keepdim=True).expand_as(a)],2))
def train(k,seed,out):
    setup(seed);d=mixed([j for j in range(144)if j%4<2])
    use=d["role"]<=(1 if k=="chosen"else 2)
    level,change,b,ds=[v[use]for v in samples(d)]
    x=inputs(level,change,k);mu=x.mean((0,1));sd=x.std((0,1)).clip(.05)
    p=d["subject"][use];assert (p%4<2).all()
    y=np.concatenate([np.arcsinh(ds/np.maximum(b,1.e-6)*1000.)[...,None],
        (ds[...,None]>1.e-7+b[...,None]*np.array([0.,.001,.01,.05]))],-1).astype("f")
    X=torch.tensor(((x-mu)/sd).clip(-8,8),device="cuda");Y=torch.tensor(y,device="cuda")
    order=torch.multinomial(torch.tensor(1./np.bincount(p)[p],device="cuda"),NSTEP*160,replacement=True).view(NSTEP,-1)
    net=Reader().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,NSTEP,eta_min=.0002)
    trace=[];w=torch.tensor([.2,.35,.7,1.5],device="cuda")
    for i in order:
        pred=net(X[i]);t=Y[i]
        reg=nn.functional.smooth_l1_loss(pred[:,:,0],t[:,:,0])
        cls=nn.functional.binary_cross_entropy_with_logits(pred[:,:,1:],t[:,:,1:],reduction="none")
        loss=.2*reg+(cls*w).sum(-1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();lr.step()
        trace.append(loss.detach())
    v=torch.stack(trace).cpu().numpy();assert np.isfinite(v).all()
    np.savez(out/"record.npz",mean=mu,scale=sd,loss=v)
    torch.save(net.cpu().state_dict(),out/"net.pt")
    result(dict(method=k,seed=seed,parents=len(set(p)),examples=len(p),steps=NSTEP,last=v[-40:].mean().item()))
def jobs():return [(k,s)for s in INIT for k in MODES]
def plan():
    f=SOURCE+tuple(sorted(files([j for j in range(144)if j%4<2])))
    q={key(k,s):Task("mx_uqfit.py",(k,s),files=f,gpu=1600)for k,s in jobs()}
    q["summary"]=Task("mx_uqfit.py",("summary",),tuple(q));return q
@torch.no_grad()
def risk(k,x,d):
    if k in SIMPLE:return ((d if k=="positive"else abs(d))/np.maximum(abs(x),1.e-5)).max(1)
    z=inputs(x,d,k);rows=[]
    for s in INIT:
        p=verify(DIR/"uqfit"/key(k,s))
        a=Reader();a.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        with np.load(p/"record.npz")as f:u=torch.from_numpy(((z-f["mean"])/f["scale"]).clip(-8,8))
        rows.append(a.eval()(u)[...,4].sigmoid().numpy())
    return np.mean(rows,0).max(1)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(*t))/"result.json").read_text())for t in jobs()]
        export(out/"training.csv",rows);result(dict(runs=len(rows),steps=sum(q["steps"]for q in rows)))
    else:train(sys.argv[1],int(sys.argv[2]),out)
