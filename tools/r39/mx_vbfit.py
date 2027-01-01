"""Time-shared conditional correction for measured states and controller-side actuator variables."""
from mx_vbdata import GROUP,DIR,TOP,F,groups,key,Task,verify,dep,result,Path,np,os,sys,json
from qx_stats import export
from jx_state import setup
import torch,time
from torch import nn
SEEDS=(70201,70202,70203)
MODES=("paired","single","gru")
STEPS=1750
FF=F+("mx_vbfit.py","qx_stats.py","jx_state.py",DIR/"vbdata/summary/done.json")
def data(split):
    d=[]
    for s,i in groups():
        if s!=split:continue
        with np.load(verify(DIR/"vbdata"/key(s,i))/"train.npz")as t:
            d.append({k:t[k]for k in ("x","y","prior","peaks")})
    return {k:np.concatenate([a[k]for a in d])for k in d[0]}
def anchor(x):
    amps=abs(x[...,35:41]);z=x[...,53:66]
    return np.concatenate((np.zeros((*x.shape[:-1],53),dtype=x.dtype),z,np.maximum(z[...,:1],0.),
           amps,abs(z[...,7:]),amps,abs(z[...,7:])),axis=-1)
def targets(d):
    y=np.concatenate((d["y"],d["peaks"]),-1)
    y[...,53:66]+=d["prior"]
    return y
def tensor(x,dev):return torch.as_tensor(x,device=dev,dtype=torch.float32)
def tag(k,s):return k+str(s)
def receipt(k):return tuple(DIR/"vbfit"/tag(k,s)/"done.json"for s in SEEDS)
def scaling(x):
    a=x.reshape(-1,x.shape[-1]).astype(float)
    return a.mean(0).astype("f"),np.maximum(1.e-6,a.std(0)).astype("f")
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(178,128),nn.SiLU(),nn.Linear(128,96))
        self.memory=nn.GRU(96,128,batch_first=True)
        self.head=nn.Sequential(nn.Linear(224,160),nn.SiLU(),nn.Linear(160,182))
    def forward(self,x):
        u=self.stem(x);h=self.memory(u)[0];a,b=self.head(torch.cat((u,h),-1)).chunk(2,-1)
        return a,.06+1.85*torch.sigmoid(b)
def train(k,seed,d,steps,out):
    start=time.monotonic();setup(seed)
    x=d["x"];y=targets(d)
    assert x.shape[1:]==(2,3,64,178)and y.shape[-1]==91
    assert abs(x[...,53:66]-d["prior"]).max()<1.e-4
    if k!="gru":y-=anchor(x)
    xp,xs=scaling(x);yp,ys=scaling(y)
    x=tensor(np.clip((x-xp)/xs,-12,12),"cuda")
    y=tensor((y-yp)/ys,"cuda")
    model=Model().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00009)
    log=[];order=torch.randint(len(y),(steps,32),device="cuda")
    scale=tensor(np.r_[np.full(6,1/6),np.full(5,.6/5),np.full(42,1./42),1.,np.full(12,1/12),np.full(25,.75/25)],"cuda")
    for ids in order:
        obs=x.index_select(0,ids);gt=y.index_select(0,ids)
        pred,sd=model(obs.flatten(0,2));err=pred.view_as(gt)-gt;sd=sd.view_as(gt)
        density=(.03+err.square()).sqrt()+.055*(sd.log()+.5*(err/sd).square())
        level=(density*scale).sum(-1).mean()
        mechanism=((err[:,0]-err[:,1]).abs()*scale).sum(-1).mean()
        action=((err[:,:,[1,2]]-err[:,:,:1]).abs()*scale).sum(-1).mean()
        loss=level+(.19*mechanism+.16*action if k=="paired"else 0.)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5)
        opt.step();sch.step()
        log.append(torch.stack((level,mechanism,action)).detach())
    log=torch.stack(log).cpu().numpy();assert np.isfinite(log).all()
    if out:
        np.savez(out/"trace.npz",loss=log)
        np.savez(out/"norm.npz",xp=xp,xs=xs,yp=yp,ys=ys)
        torch.save(model.cpu().state_dict(),out/"weights.pt")
    return dict(kind=k,seed=seed,n=len(y),steps=len(log),level=float(log[-32:,0].mean()),
          mechanism=float(log[-32:,1].mean()),action=float(log[-32:,2].mean()),elapsed=time.monotonic()-start,
          peak_MB=torch.cuda.max_memory_allocated()/1.e6)
def models(k,dev="cpu"):
    banks=[]
    for path in receipt(k):
        p=verify(path.parent);net=Model()
        net.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        banks.append((net.eval().to(dev),dict(np.load(p/"norm.npz"))))
    return k,dev,banks
@torch.no_grad()
def infer(x,bank):
    k,dev,banks=bank
    y=[];spread=[]
    for model,s in banks:
        a=tensor(np.clip((x-s["xp"])/s["xs"],-12,12),dev);b,c=model(a)
        y.append(b.cpu().numpy()*s["ys"]+s["yp"])
        spread.append(c.cpu().numpy()*s["ys"])
    y=np.stack(y).astype(float)
    if k!="gru":y+=anchor(x)
    return y.mean(0),np.sqrt(y.var(0)+np.mean(np.square(spread),0)),y
def plan():
    f=FF+tuple(DIR/"vbdata"/key(s,i)/"done.json"for s,i in groups()if s=="fit")
    q={tag(k,j):Task("mx_vbfit.py",(k,j),files=f,gpu=5000)for j in SEEDS for k in MODES}
    q["summary"]=Task("mx_vbfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(k,j))/"result.json").read_text())for j in SEEDS for k in MODES]
        export(out/"training.csv",a);result(dict(runs=len(a),steps=sum(t["steps"]for t in a)))
    else:result(train(sys.argv[1],int(sys.argv[2]),data("fit"),STEPS,out))
