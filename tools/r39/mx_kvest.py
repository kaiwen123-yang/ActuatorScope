"""Residual shared-mechanism calibration on a frozen six-axis estimator under feedback."""
from kv_learn import *
from mx_flow import Task,dep,result,verify_graph
from base39 import export
import os,sys,json
from pathlib import Path
KINDS=("hybrid","local","identity","flat")
STEPS=1280
def features(d,s=None):
    a=d["obs"];h=d["hidden"];j=a[...,6:].reshape(*a.shape[:-1],6,10)
    anchor=np.concatenate((a[...,:1],j[...,2],j[...,3]),-1)
    if s is None:
        mu,sd=stats(j);m,v=stats(a[...,:6]);u,w=stats(h)
        s=dict(mu=mu,sd=sd,m=m,v=v,u=u,w=w)
    return (standard(j,s["mu"],s["sd"]),standard(a[...,:6],s["m"],s["v"]),
           standard(h,s["u"],s["w"]),anchor),s

class State(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name
        self.register_buffer("ids",torch.eye(6))
        self.register_buffer("units",torch.tensor([.06]+[.004]*6+[.012]*6))
        self.local=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,24))
        self.context=nn.Sequential(nn.Linear(118,48),nn.SiLU(),nn.Linear(48,24))
        self.axes=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,3))
        self.flat=nn.Sequential(nn.Linear(178,64),nn.SiLU(),nn.Linear(64,13))
    def forward(self,j,a,h,initial):
        ids=self.ids.expand(*j.shape[:-1],6)
        if self.name!="identity":ids=ids*0.
        if self.name=="local":h=h*0.
        z=self.local(torch.cat((j,ids),-1))
        c=self.context(torch.cat((a,h),-1)).unsqueeze(-2).expand_as(z)
        v=self.axes(torch.cat((z,c),-1))
        delta=torch.cat((v[...,0].mean(-1,keepdim=True),v[...,1],v[...,2]),-1)
        free=self.flat(torch.cat((a,h,j.flatten(-2)),-1))
        delta=free if self.name=="flat"else delta
        return initial+self.units*delta
    def loss(self,j,a,h,initial,y):
        v=self(j,a,h,initial)
        error=(v-y)/self.units
        dist=error[:,:,1:]-error[:,:,:1]
        return rho(error).mean()+.32*rho(error[...,0]).mean()+.25*rho(dist).mean()

def fit(name,s,out=None):
    setup(s);pilot=out is None
    d=arrays("fit","stream",pilot=pilot)
    y=arrays("fit","targets",["state"],pilot=pilot)["state"]
    x,spec=features(d);model=State(name)
    log=optimize(model,(*x,y),32 if pilot else STEPS,8,s)
    net=model.cpu().eval()
    sample=tensors([q[:1]for q in x],"cpu")
    with torch.no_grad():
        a=net(*sample)
        r=net(*(q[:,:,0,15]for q in sample))
        gap=float(abs(r-a[:,:,0,15]).max());assert gap<1.e-5
    if pilot:return gap
    save(out/"stats.npz",**spec);save(out/"curve.npz",trace=log)
    torch.save(model.state_dict(),out/"state.pt")
    result(dict(method=name,seed=s,n=len(y),steps=len(log),packet_gap=gap,tail=float(log[-50:,0].mean())))

def read_state(name,s):
    path=verify(DIR/"kvest"/nid(name,s))
    model=State(name);model.load_state_dict(torch.load(path/"state.pt",map_location="cpu",weights_only=True))
    return model.eval(),dict(np.load(path/"stats.npz"))

@torch.no_grad()
def predict(name,out):
    d=arrays("check","stream")
    seq=[]
    for s in KV_SEEDS:
        model,spec=read_state(name,s)
        x,_=features(d,spec)
        seq.append(model(*tensors(x,"cpu")).numpy())
    v=np.stack(seq);assert np.isfinite(v).all()
    save(out/"pred.npz",state=v)
    result(dict(method=name,n=len(v[0])))
def grade(out):
    d=arrays("check","stream")
    y=arrays("check","targets",["state"])["state"].astype(float);n=len(y)
    base=features(d)[0][-1]
    v={"original":base[None]}
    for k in KINDS:v[k]=np.load(dep("pred_"+k)/"pred.npz")["state"]
    values={}
    for k,x in v.items():
        e=x-y
        def rms(q):return np.sqrt(np.square(q).mean((-1,-2))).mean((-1,-2))
        # Mean of trajectory RMS within a parent. Driver-change contrast is computed before RMS.
        values[k]=np.stack((rms(e[...,:1]),rms(e[...,1:7]),rms(e[...,7:]),
              rms(e[...,25:46,:1]),rms(e[...,25:46,7:]),rms(e[:,:,1:,...,24:51,:1]-e[:,:,:1,...,24:51,:1])),axis=-1)
    keys=("force_N","velocity_rad_s","shaft_Nm","edit_force_N","edit_shaft_Nm","change_force_N")
    tests=[("hybrid",r)for r in v if r!="hybrid"]+[("local","original"),("flat","original")]
    tables=report(values,v,keys,tests,groups(n))
    for k,rows in tables.items():export(out/(k+".csv"),rows)
    result(dict(n=n,steps=STEPS,methods=KINDS,tests=len(tables["pairs"]),seeds=KV_SEEDS,
         max_packet_gap=max(json.loads((dep(nid(k,s))/"result.json").read_text())["packet_gap"]for k in KINDS for s in KV_SEEDS)))
def plan():
    verify_graph("kvworld",True)
    jobs={nid(k,s):Task("mx_kvest.py",("fit",k,s),files=L_FILES,gpu=2600)for s in KV_SEEDS for k in KINDS}
    for k in KINDS:jobs["pred_"+k]=Task("mx_kvest.py",("predict",k),tuple(nid(k,s)for s in KV_SEEDS))
    jobs["summary"]=Task("mx_kvest.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":fit(sys.argv[2],int(sys.argv[3]),out)
    elif key=="predict":predict(sys.argv[2],out)
    else:grade(out)
