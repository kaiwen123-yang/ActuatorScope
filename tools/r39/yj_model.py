"""Update the same local actuator differential using only packets already available before committing u30."""
from yb_model import Port,torch,nn,block,np
from mx_ybfit import (arrays,blocks,pack,design,stats,rms,legal,DIR,verify,key,GROUP,check,tensors,Task,
        Path,os,json,sys,setup,optimize,save,result,dep,export,time,F,sources,name)
from kv_learn import standard
from mx_yjdata import FILES,token,chunks
from zs_read import PEAK,clocks,IDX
KINDS=("three","none","one","two","four","five","commands","measurements","winner","recurrent","no_sensor")
SEEDS=(66601,66602,66603)
CUTS=dict(none=0,one=1,two=2,three=3,four=4,five=5)
START=tuple(dict.fromkeys(F+FILES+("yj_model.py","mx_yjdata.py","mx_ybfit.py","yb_model.py","zt_model.py",
        DIR/"yjdata/summary/done.json")))
def replicate(x):return np.repeat(x,2,axis=0)
def flatten(v):return v.swapaxes(1,2).reshape(-1,2,*v.shape[3:])
def elapsed(k,n):
    obs=[]
    for t,j in chunks():
        if t==k and j<n:
            with np.load(verify(DIR/"yjdata"/key(k,j))/"arrival.npz")as f:obs.append(f["observed"])
    return np.concatenate(obs)[:n]
def inputs(k,n=None):
    if n is None:n=GROUP[k][1]
    assert n%12==0
    x={f:v[:n]for f,v in legal(k).items()}
    X,K=zip(*(arrays(k,j)for j in range(0,n,12)))
    z=pack(x,np.concatenate(X),np.concatenate(K))
    out={f:replicate(v)for f,v in z.items()}
    out["new"]=flatten(elapsed(k,n))-out["X"][:,:,:5,43:]
    return out
def labels(k,n):
    values=[];peak=[];br=[];gr=[]
    for i in range(n):
        with np.load(verify(DIR/"wameasure"/token(k,i,0))/"response.npz")as a:
            V=a["hold"];y=a["y"][:,:,0][:,:,IDX];p=clocks(V,y[...,PEAK])
            peak.append(np.eye(40,dtype="f")[1+p])
        if i%4==0:
            with np.load(verify(DIR/"yaports"/key(k,i))/"response.npz")as q:
                sensors=q["sensors"];W=q["W"][:,:,:,0];G=q["G"][:,:,:,0]
            br.append(np.moveaxis(W,3,-1));gr.append(G)
        values.append(np.concatenate((V,sensors[i%4]),-1))
    ans=dict(level=flatten(np.stack(values)).astype("f"),peak=flatten(np.stack(peak)),
             W=flatten(np.concatenate(br)),G=flatten(np.concatenate(gr)).astype("f"))
    assert ans["W"].shape==(2*n,2,39,61,48) and ans["G"].shape==(2*n,2,30,48)
    return ans
def scales(d,y):
    s={}
    for k in ("h","aux","ref","new"):s[k+"0"],s[k+"1"]=stats(d[k])
    s["center"]=rms(y["level"]-d["X"],(0,1,2))
    s["w0"]=rms(d["W"],(0,1,2,4))
    s["w1"]=rms(y["W"]-d["W"],(0,1,2,4))
    s["g0"]=rms(y["G"],(0,1,3));s["inc"]=rms(y["G"][:,1]-y["G"][:,0],(0,2))
    for k in ("g0","inc"):s[k][5]=max(s[k][5],s[k][4])
    s["p0"]=np.maximum(s["center"][30:43],1.e-5)
    return s
def observed(d,s,kind):
    # Tensor padding lets the parent operator use the same train and deployment signatures.
    h,*z=design(d,s)
    obs=standard(d["new"],s["new0"],s["new1"])
    obs[:,:,CUTS.get(kind,3):]=0.
    if kind=="commands":obs[:,:,:,6:]=0.
    elif kind=="measurements":obs[:,:,:,:6]=0.
    x=np.zeros((*h.shape[:2],30,h.shape[-1]),dtype="f");x[:,:,:25]=h;x[:,:,25:,:18]=obs
    return (x,*z)
class Incoming(Port):
    def __init__(self,kind,s):
        super().__init__(kind if kind in ("winner","recurrent","no_sensor")else "joint",s)
        self.scheme=kind
        self.arrive=nn.GRU(18,80,batch_first=True)
        self.transfer=block(160,96,80)
    def forward(self,h,p,r,v,W,past,square):
        n,g=h.shape[:2];flat=lambda q:q.flatten(0,1)
        f=flat(h)
        h0=self.read(self.frame(f[:,:25]),self.seed(flat(p))[None].contiguous())[1]
        obs=f[:,25:,:18]
        cut=CUTS.get(self.scheme,3)
        if self.scheme=="commands":obs=torch.cat((obs[:,:,:6],obs[:,:,6:]*0.),-1)
        elif self.scheme=="measurements":obs=torch.cat((obs[:,:,:6]*0.,obs[:,:,6:]),-1)
        obs=torch.cat((obs[:,:cut],obs[:,cut:]*0.),1)
        b=self.arrive(obs,h0)[1]
        h1=h0+self.transfer(torch.cat((h0,b),-1))
        c=self.run(flat(r),h1)[0]
        delta=self.drift(c)*self.center
        adj=torch.cat((delta[:,:,:43],delta[:,:,43:49]*self.free,delta[:,:,49:]),-1)
        z,J=self.project(flat(v)+adj,self.dynamics(c,flat(W)))
        G,P=self.costs(c,z,J,flat(past),flat(square))
        return tuple(q.reshape(n,g,*q.shape[1:])for q in (z,J,G,P))
def checks(net,v):
    a=check(net,v)
    h,*x=tensors([j[:3]for j in v],"cpu")
    with torch.no_grad():
        q=net(h,*x);alter=h.clone()
        k=net.scheme;cut=CUTS.get(k,3);alter[:,:,25+cut:,:18]+=1.
        if k=="commands":alter[:,:,25:,6:18]+=.9
        if k=="measurements":alter[:,:,25:,:6]+=.9
        future=max(float(abs(z-y).max())for z,y in zip(q,net(alter,*x)))
        alter[:,:,25:,:18]+=.3
        seen=float(abs(q[2]-net(alter,*x)[2]).max())
        assert future==0. and (bool(cut)==(seen>0.)),(k,future,seen)
    return dict(a,drop=future,response=seen)
def learn(k,j,out=None,n=432,steps=2400):
    setup(j);start=time.perf_counter();d=inputs("fit",n);y=labels("fit",n)
    s=scales(d,y);v=observed(d,s,k)
    m=Incoming(k,s);mask=np.ones((2*n,2,61,48),dtype="f")
    log=optimize(m,(*v,y["level"],y["W"],y["G"],y["peak"],mask),steps,24,j)
    assert np.isfinite(log).all()and log[:,0].max()<300.
    m.cpu().eval();a=checks(m,v)
    r=dict(kind=k,seed=j,n=n,steps=steps,begin=float(log[:40,0].mean()),end=float(log[-40:,0].mean()),
           memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start,**a)
    if out is not None:
        torch.save(m.state_dict(),out/"net.pt");save(out/"spec.npz",**s);save(out/"trace.npz",trace=log)
        result(r)
    return r
def load(k,device="cpu"):
    models=[]
    for i in SEEDS:
        p=verify(DIR/"yjfit"/name(k,i))
        s=dict(np.load(p/"spec.npz"));m=Incoming(k,s)
        m.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        models.append((m.to(device).eval(),s))
    return models
@torch.no_grad()
def predict(d,m,device="cpu",chunk=12):
    k=m[0][0].scheme;v=[]
    for j in range(0,len(d["h"]),chunk):
        x={a:b[j:j+chunk]for a,b in d.items()}
        args=tensors(observed(x,m[0][1],k),device)
        nets=[net(*args)for net,_ in m]
        p={}
        for i,key0 in enumerate(("z","W","G","prob")):
            a=torch.stack([t[i]for t in nets]);p[key0]=a.mean(0).cpu().numpy()
            if key0=="G":p["votes"]=a.transpose(0,1).cpu().numpy()
        v.append(p)
    ds={k:np.concatenate([p[k]for p in v])for k in v[0]}
    assert all(np.isfinite(x).all()for x in ds.values())
    return ds
