"""Scale-preserving, paired cost residual and probability prediction on real accepted and rejected actions."""
from mx_ubbranch import BFILES,POP,TOP,DIR,verify,dep,Task,result,tag,pairs,TYPES,np,os,sys,Path,json,export
from jx_state import setup
import torch
from torch import nn
GRAPHS=("ubbranch","ublate")
TRAIN=("selected","mixed","extended","level")
SEEDS=(72101,72102,72103)
STEPS=1150
NORM=np.r_[.001,.001,.001,.001,.001,.001,np.full(24,.0005)]
UF=BFILES+("mx_ucnet.py","mx_ublate.py","jx_state.py",TOP/"experiments/r39/uc_learning.md",
           *(DIR/g/"summary"/"done.json"for g in GRAPHS))
def package(g,j):return DIR/g/tag(*POP[j])
def get(jobs,phases=GRAPHS):
    rows=[]
    for j in jobs:
        for kind,g in enumerate(phases):
            d,l=pairs(verify(package(g,j)))
            ix=np.where(d["role"]>0)[0];p=l[ix]
            if not len(ix):continue
            v={k:np.stack((d[k][p],d[k][ix]),1)for k in ("high","pred","usim","uv","true","cmd")}
            v.update(subject=np.full(len(ix),j),stage=np.full(len(ix),kind),role=d["role"][ix],
              info=d["raw"][ix],state=d["state"][ix],h=d["h"][ix],rep=d["rep"][ix])
            rows.append(v)
    return {k:np.concatenate([d[k]for d in rows])for k in rows[0]}
def encode(high,pred,usim,uv,cmd,info,state):
    # 30 rows per pair, 6 task costs followed by 24 electromechanical costs.
    base=high[:,0];width=NORM+.001*np.abs(base)
    p=pred[:,0];m=p.mean(1);n=len(base);D=high[:,1]-base
    vector=pred[:,1]-p
    chan=np.arange(30);joint=(chan-6)%6
    hot=np.broadcast_to(np.eye(30),(n,30,30))
    def ascols(a):return np.asarray(a)[:,joint]
    def rep(a):return np.broadcast_to(a[:,None],base.shape)
    def wave(u):return np.sqrt(np.mean(u*u,axis=1))
    def local(a):return np.where(chan[None]<6,rep(np.sqrt(np.mean(a*a,1))),ascols(a))
    # Anchor features do not vary between candidates that share this prefix.
    quiet=np.stack((np.arcsinh(base/NORM),np.arcsinh((m-base)/width),np.arcsinh(p.std(1)/width),
        local(state[:,:6]),local(info[:,35:41]),local(info[:,60:66]),local(wave(uv[:,0]-usim[:,0].mean(1)))*1000.,
        local(wave(cmd[:,0]))*1000.,rep(info[:,53]),rep(info[:,5])),2)
    U=uv[:,1]-uv[:,0];S=usim[:,1]-usim[:,0];z=cmd[:,1]-cmd[:,0]
    ans=np.stack((np.arcsinh(D/width),np.arcsinh(vector.mean(1)/width),np.arcsinh(vector.std(1)/width),
        np.arcsinh(vector.min(1)/width),np.arcsinh(vector.max(1)/width),
        local(wave(U))*1000.,local(wave(z))*1000.,local(wave(U-S.mean(1)))*1000.,
        local((uv[:,0]*U).mean(1))*1000.,local(U.mean(1))*1000.,local(np.abs(U).max(1))*1000.,
        rep(np.linalg.norm(z,axis=(1,2)))*1000.,rep(np.arcsinh(D[:,1]/width[:,1])),rep(np.abs(D/width).max(1))),2)
    X=np.concatenate((hot,quiet,ans),-1).astype("f")
    assert X.shape==(n,30,54)and np.isfinite(X).all()
    return X,width
def features(d):return encode(*(d[k]for k in ("high","pred","usim","uv","cmd","info","state")))
def truth(d,width):
    y=d["true"];diff=y[:,1]-y[:,0]
    return np.concatenate([np.arcsinh(diff/width)[...,None],(diff[...,None]>1.e-7+y[:,0,:,None]*np.r_[0.,.01,.05])],2).astype("f")
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=nn.Sequential(nn.Linear(54,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,5))
    def forward(self,x):
        u=self.layer(x)
        return self.head(torch.cat([u,u.mean(1,keepdim=True).expand_as(u)],2))
def fits():return [(k,s)for s in SEEDS for k in TRAIN]
def key(k,s):return k+str(s)
def train(k,seed,out):
    setup(seed)
    d=get([j for j in range(144)if j%4<2])
    mask=d["role"]<=dict(selected=1,mixed=2,extended=5,level=2)[k]
    d={f:z[mask]for f,z in d.items()};p=d["subject"];assert (p%4<2).all()
    x,scale=features(d);y=truth(d,scale)
    if k=="level":x[:,:,40:]=0.
    mean=x.mean((0,1));std=x.std((0,1)).clip(.02)
    X=torch.as_tensor(((x-mean)/std).clip(-8,8),device="cuda")
    Y=torch.as_tensor(y,device="cuda")
    # Uniform parents, then uniform eligible interventions per parent.
    hist=np.bincount(p);pr=1./hist[p]
    ids=torch.multinomial(torch.as_tensor(pr,device="cuda"),STEPS*160,replacement=True).view(STEPS,160)
    net=Model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.01)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00008)
    trace=[]
    weight=torch.tensor([2.,2.,1.,1.,1.,1.]+[1.]*24,device="cuda")
    for ix in ids:
        a=net(X.index_select(0,ix));b=Y.index_select(0,ix)
        e=a[:,:,0]-b[:,:,0];s=.04+2.5*a[:,:,1].sigmoid()
        reg=(.01+e.square()).sqrt()+.035*(s.log()+.5*(e/s).square())
        score=nn.functional.binary_cross_entropy_with_logits(a[:,:,2:],b[:,:,1:],reduction="none").mean(-1)
        loss=((reg+.65*score)*weight).mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();lr.step()
        trace.append(torch.stack((loss,reg.mean(),score.mean())).detach())
    z=torch.stack(trace).cpu().numpy()
    assert np.isfinite(z).all()
    torch.save(net.cpu().state_dict(),out/"weights.pt")
    np.savez(out/"fit.npz",mean=mean,sd=std,log=z)
    result(dict(kind=k,seed=seed,n=len(set(p)),examples=len(p),selected=int((d["role"]==1).sum()),denied=int((d["role"]==2).sum()),
        steps=len(z),last=float(z[-40:,0].mean()),memory_MB=torch.cuda.max_memory_allocated()/1.e6))
def receipts():return tuple(DIR/"ucnet"/key(k,s)/"done.json"for k,s in fits())
def bank(k):
    v=[]
    for s in SEEDS:
        p=verify(DIR/"ucnet"/key(k,s));net=Model()
        net.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        with np.load(p/"fit.npz")as z:v.append((net.eval(),z["mean"],z["sd"]))
    return k,v
@torch.no_grad()
def predict(data,X,width):
    k,nets=data
    if k=="level":X=X.copy();X[:,:,40:]=0.
    y=torch.stack([net(torch.from_numpy(((X-mean)/sd).clip(-8,8)))for net,mean,sd in nets])
    return dict(delta=torch.sinh(y[...,0].clamp(-9,9)).mean(0).numpy()*width,
          sigma=(.04+2.5*y[...,1].sigmoid()).mean(0).numpy()*width,prob=y[...,2:].sigmoid().mean(0).numpy())
def plan():
    f=UF+tuple(package(g,j)/"done.json"for g in GRAPHS for j in range(144)if j%4<2)
    q={key(k,s):Task("mx_ucnet.py",(k,s),files=f,gpu=3600)for k,s in fits()}
    q["summary"]=Task("mx_ucnet.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        z=[json.loads((dep(key(k,s))/"result.json").read_text())for k,s in fits()]
        export(out/"training.csv",z);result(dict(runs=len(z),steps=sum(t["steps"]for t in z)))
    else:train(sys.argv[1],int(sys.argv[2]),out)
