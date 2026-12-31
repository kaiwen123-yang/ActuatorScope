"""Belief and opportunity from legal packets. Simulated parameters and future histories are labels only."""
from mx_zkbench import SPLITS,batches,TAPS,ZFILES
from mx_flow import result,verify,Task,DIR
from kv_learn import stats,standard,tensors,optimize,setup,torch,nn,save
from pathlib import Path
import numpy as np,sys,os,time,json
KINDS=("joint","passive","nofeedback","flat")
INIT=(48201,48202,48203)
STATEFILES=ZFILES+("mx_zkbench.py","kv_learn.py","mx_zkstate.py")
def label(k,s):return k+str(s)
def read(split,part,keys=None,small=False):
    rows=[]
    for tag in (batches(split)[:4]if small else batches(split)):
        with np.load(verify(DIR/"zkbench"/tag)/(part+".npz"))as a:
            rows.append({k:a[k]for k in (keys or a.files)})
    return {k:np.concatenate([q[k]for q in rows])for k in rows[0]}
def truth(d,t):
    material=t["material"];geo=np.stack([(material[...,0]-d["nominal"])*1000.,
          np.log(material[...,1]/900.),(material[...,2]-10.)/6.,material[...,3],material[...,4]],-1)
    # Referred gain relative to the identified nominal driver, k=24 state error at the cut.
    return np.concatenate([t["shift"],geo,t["true"]-d["anchor"],
           (t["force"][...,24]-d["est"][...,24,0])[...,None],t["gain"].mean(-1,keepdims=True)],-1)
def inputs(d,s=None):
    x=d["per"];a=np.concatenate((d["obs"],d["memory"]),-1)
    # Shared units by port, global context and device calibration.
    v=d["diag"]
    if s is None:
        xp,xs=stats(x);ap,ac=stats(a);d0,ds=stats(v)
        s=dict(xp=xp,xs=xs,ap=ap,ac=ac,d0=d0,ds=ds)
    p=standard(x,s["xp"],s["xs"])
    p=np.concatenate([p,np.diff(p,axis=-3,prepend=p[...,:1,:,:])],-1)
    u=standard(a,s["ap"],s["ac"])
    return (p,u,standard(v,s["d0"],s["ds"])),s
class Posterior(nn.Module):
    def __init__(self,key):
        super().__init__();self.key=key
        self.global_read=nn.Sequential(nn.Linear(269,96),nn.SiLU(),nn.Linear(96,64))
        self.memory=nn.GRU(64,80,batch_first=True)
        self.start=nn.Linear(20,80)
        self.port=nn.GRU(104,32,batch_first=True)
        self.part=nn.Sequential(nn.Linear(112,72),nn.SiLU(),nn.Linear(72,16))
        self.global_head=nn.Sequential(nn.Linear(132,72),nn.SiLU(),nn.Linear(72,14))
        self.all=nn.Sequential(nn.Linear(100,160),nn.SiLU(),nn.Linear(160,110))
    def forward(self,p,u,v):
        a,b=p.shape[:2]
        x=p.reshape(-1,25,6,24);g=u.reshape(-1,25,125);w=v.reshape(-1,20)
        if self.key=="nofeedback":
            x=torch.cat((x[:,:20],x[:,19:20].expand(-1,5,-1,-1)),1)
            g=torch.cat((g[:,:20],g[:,19:20].expand(-1,5,-1)),1)
            # Static dimensions only: replace k=24 updates and surface fit.
            w=torch.cat((w[:,:7],w[:,7:14]*0.,w[:,14:]),-1)
        features=self.global_read(torch.cat((x.flatten(-2),g),-1))
        z=self.memory(features,self.start(w)[None].contiguous())[0]
        if self.key=="flat":
            out=self.all(torch.cat((z[:,-1],w),-1)).reshape(a,b,2,55)
        else:
            q=torch.cat((x,z[:,:,None].expand(-1,-1,6,-1)),3).transpose(1,2)
            h=self.port(q.reshape(-1,25,104))[1][0].reshape(a*b,6,32)
            j=self.part(torch.cat([h,z[:,None,-1].expand(-1,6,-1)],-1)).reshape(a*b,6,2,8).permute(0,2,3,1)
            common=self.global_head(torch.cat((z[:,-1],w,h.mean(1)),-1)).reshape(a*b,2,7)
            out=torch.cat((j[:,:,0],common[:,:,:5],j[:,:,1:].flatten(-2),common[:,:,5:]),-1).reshape(a,b,2,55)
        return out[:,:,0],.04+1.95*torch.sigmoid(out[:,:,1])
    def loss(self,p,u,v,y):
        mu,sigma=self(p,u,v)
        e=(mu-y)
        r=torch.sqrt(.09+e.square())+.10*(torch.log(sigma)+.5*(e/sigma).square())
        return .5*r[...,:6].mean()+.22*r[...,6:11].mean()+.25*r[...,11:53].mean()+.4*r[...,53:].mean()
def fit(k,j,out,steps=2200):
    start=time.perf_counter();setup(j);pilot=steps<100
    d=read("train","legal",small=pilot);t=read("train","truth",small=pilot)
    x,s=inputs(d);y=truth(d,t)
    if k=="passive":x=tuple(z[:,:1]for z in x);y=y[:,:1]
    center,unit=stats(y);s.update(center=center,unit=unit)
    model=Posterior(k);log=optimize(model,(*x,standard(y,center,unit)),steps,32,j)
    net=model.cpu().eval();tst=tensors([z[:4]for z in x],"cpu")
    with torch.no_grad():
        q=net(*tst)[0]
        assert torch.isfinite(q).all()
        if k=="nofeedback":assert float((q-q[:,:1]).abs().max())<1.e-5
    z=dict(mode=k,seed=j,n=len(y),steps=len(log),last=float(log[-40:,0].mean()),wall=time.perf_counter()-start)
    if out is not None:
        torch.save(net.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"log.npz",loss=log)
        result(z)
    return z
def ensemble(k):
    out=[]
    for j in INIT:
        p=verify(DIR/"zkstate"/label(k,j))
        m=Posterior(k);m.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        out.append((m.eval(),dict(np.load(p/"spec.npz"))))
    return out
@torch.no_grad()
def predict(d,nets,dev="cpu"):
    means=[];sigma=[]
    for m,s in nets:
        x,_=inputs(d,s);v,r=m.to(dev)(*tensors(x,dev))
        means.append(v.cpu().numpy()*s["unit"]+s["center"]);sigma.append(r.cpu().numpy()*s["unit"])
    return np.mean(means,0),np.sqrt(np.mean(np.square(sigma),0)+np.var(means,axis=0))
def plan():
    files=STATEFILES+tuple(DIR/"zkbench"/t/"done.json" for t in batches("train"))
    return {label(k,j):Task("mx_zkstate.py",(k,j),files=files,gpu=6000)for j in INIT for k in KINDS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
