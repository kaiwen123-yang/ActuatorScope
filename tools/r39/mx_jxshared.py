"""Mechanism check on NAD. Shared scalar actuator maps with and without a learned reliability matrix.
Contact directions, test offsets and wrist environment channels are not model inputs.
"""
from jx_omx import *
from mx_jxomxfit import setup,asGPU
from mx_jxomxscore import metric,FIELDS
from mx_jxomxaxis import selected,breakdown
from mx_jxomxfit2 import finite_center
import torch
from torch import nn
import os,sys

SH_FILES=OMX_FILES+("mx_jxomxfit.py","mx_jxomxfit2.py","mx_jxomxaxis.py","mx_jxomxscore.py",
     "mx_jxofficial.py",DIR/"jxomxaxis/summary/done.json")
SH_NN=("shared","weighted","independent")
SH_FOLDS=("all","x","y","z")
def features(d):
    idx=np.arange(len(d["x"]))[:,None]-np.minimum(d["at"][:,None],np.arange(8,-1,-1)[None])
    assert not (idx>np.arange(len(idx))[:,None]).any()
    np.testing.assert_array_equal(d["rec"][idx],np.repeat(d["rec"][:,None],9,1))
    a=d["x"][idx].astype(float)
    current=a[...,10:14]*.001
    err=a[...,31:35];speed=a[...,15:19]
    dq=np.diff(a[...,5:9],axis=1,prepend=a[:,:1,5:9])
    w=np.exp(np.arange(-5,1)/3.);w/=w.sum()
    def avg(z):return np.einsum("t,ntc->nc",w,z[:,-6:])
    memory=np.zeros((len(a),4))
    for v in dq.transpose(1,0,2):memory=memory*np.exp(-abs(v)/.008-.05)+np.tanh(v/.008)
    return np.stack([avg(current),avg(err),avg(speed),avg(dq),memory,current[:,-1]-avg(current),
      err[:,-1]-avg(err),current[:,-1]-current[:,:3].mean(1),err[:,-1]-err[:,:3].mean(1),
      np.mean(speed[:,-2:],axis=1)-speed[:,:2].mean(1)],-1)
def scale(d,info=None):
    z=features(d)
    if info is None:
        ids=d["free"]
        mu=z[ids].mean(0)
        sigma=np.sqrt(np.mean((z-mu)**2,axis=(0,1)))
        info=(mu,sigma.clip(1.e-6))
    return ((z-info[0])/info[1]).clip(-10.,10.).astype("f"),info
def train_data(fold):
    tr,t=get_split("train")if fold=="all"else selected(fold)
    x,stats=scale(dict(tr,free=t["free"]))
    y=t["force"].copy()
    y[t["free"]]=0.
    z=x.reshape(-1,10).astype(float)
    torque=np.einsum("nca,nc->na",tr["J"],y)
    weights=np.where(t["free"],.35,1.)/np.bincount(tr["rec"])[tr["rec"]]
    v=z.T*np.repeat(weights,4)
    A=v@z
    coef=np.linalg.solve(A+.02*np.diag(np.diag(A).clip(1.e-8)),v@torque.ravel())
    return tr,t,x,stats,y,coef
class Torques(nn.Module):
    def __init__(self,role,coef):
        super().__init__()
        self.role=role
        self.register_buffer("coef",torch.tensor(coef,dtype=torch.float32))
        self.register_buffer("reg",torch.eye(3)*.035**2)
        self.net=nn.Sequential(nn.Linear(10,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))
    def forward(self,x,J):
        a=self.net(x);b=self.net(-x)
        tau=x@self.coef+.12*(a[...,0]-b[...,0])
        reliability=.25+1.5*torch.sigmoid(.5*(a[...,1]+b[...,1]))
        if self.role=="shared":reliability=torch.ones_like(tau)
        if self.role=="independent":tau=x@self.coef+.24*a[...,0]
        W=J*reliability[:,None,:]
        linear=W@J.transpose(1,2)+self.reg
        force=torch.linalg.solve_ex(linear,(W@tau[...,None]))[0][...,0]
        return force,tau,reliability
    def loss(self,x,J,y,w):
        f,tau,r=self(x,J)
        target=(y[:,None,:]@J)[:,0]
        def l(z):return (torch.sqrt(1.+z*z)-1.).mean(1)
        return (w*(l((f-y)/1.5)+.3*l((tau-target)/.22)+.006*(r-1.).square().mean(1))).mean()
def fit(fold,key,s,out=None):
    setup(s)
    d,t,x,(mu,sd),target,b=train_data(fold)
    weights=np.where(t["free"],.35,1.)
    inputs=[asGPU(v)for v in (x,d["J"],target,weights)]
    rng=np.random.default_rng(s)
    steps=1800 if out is not None else 24
    lengths=np.bincount(d["rec"])
    ids=rng.integers(0,len(lengths),(steps,512))
    ix=np.r_[0,lengths.cumsum()[:-1]][ids]+(rng.random(ids.shape)*lengths[ids]).astype(int)
    np.testing.assert_array_equal(d["rec"][ix],ids)
    index=torch.as_tensor(ix,device="cuda")
    net=Torques(key,b).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    logs=[]
    for i in range(steps):
        pos=index[i]
        opt.zero_grad(set_to_none=True)
        loss=net.loss(*(v[pos]for v in inputs))
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();schedule.step();logs.append(loss.detach())
    values=torch.stack(logs).cpu().numpy()
    assert np.isfinite(values).all()
    net=net.cpu().eval()
    if out is None:return
    torch.save(net.state_dict(),out/"state.pt")
    save(out/"fit.npz",mu=mu,sd=sd,b=b,loss=values)
    result(dict(fold=fold,key=key,seed=s,steps=steps,n=len(lengths),params=sum(p.numel()for p in net.parameters())))

def node(a,k,s):return f"{a}_{k}_{s}"
@torch.no_grad()
def estimate(fold,out):
    d=validation_arrays()
    force={k:[]for k in (*SH_NN,"ridge")}
    gaps=[]
    for k in SH_NN:
        for s in OMX_SEEDS:
            path=dep(node(fold,k,s))
            with np.load(path/"fit.npz")as f:
                x=scale(d,(f["mu"],f["sd"]))[0];b=f["b"]
            net=Torques(k,b);net.load_state_dict(torch.load(path/"state.pt",map_location="cpu",weights_only=True));net.eval()
            val,t,w=net(torch.from_numpy(x),torch.from_numpy(d["J"]))
            first=net(torch.from_numpy(x[:128]),torch.from_numpy(d["J"][:128]))[0]
            gaps.append(float((val[:128]-first).abs().max()))
            force[k].append(val.numpy())
            if k=="shared":force["ridge"].append((d["P"]@(x@b)[...,None])[...,0])
    assert max(gaps)<1.e-4
    save(out/"pred.npz",**{k:np.stack(v)for k,v in force.items()})
    result(dict(fold=fold,maximum_gap=max(gaps)))

def final(out):
    records=[];trials=[];table=[]
    d,t=get_split("dev");ids=d["rec"]
    data={k:dict(np.load(dep("test_"+k)/"pred.npz"))for k in SH_FOLDS}
    fields=FIELDS+("magnitude_mse_N2","direction_cost_N2","vector_mse_N2")
    for regime in ("represented","unseen_axis"):
        for k in ("ridge",*SH_NN):
            rows=[]
            for i in range(96,102):
                direction=manifest()[i].split("/")[-3]
                axis="all"if regime=="represented"else direction.split("_")[1]
                byseed=[]
                for j,v in enumerate(data[axis][k]):
                    truth=t["force"][ids==i]
                    p=v[ids==i].astype(float)
                    a=np.r_[metric(truth,p,v[ids==i+6].astype(float)),breakdown(truth,p)]
                    byseed.append(a)
                    if k!="ridge"or not j:
                        trials.append(dict(panel=regime,method=k,seed=OMX_SEEDS[j]if k!="ridge"else 0,
                                          direction=direction,**dict(zip(fields,a))))
                rows.append(byseed)
                records.append(dict(panel=regime,method=k,direction=direction,**dict(zip(fields,np.mean(byseed,0)))))
            by=np.mean(rows,0)[:,0]
            table.append(dict(panel=regime,method=k,n=6,min_seed=by.min(),max_seed=by.max(),
                 **dict(zip(fields,np.mean(rows,(0,1))))))
    for name,q in (("summary",table),("seeds",trials),("detail",records)):export(out/(name+".csv"),q)
    result(dict(training_count=len(SH_NN)*len(SH_FOLDS)*len(OMX_SEEDS),folds=SH_FOLDS,
         gap=max(json.loads((dep("test_"+k)/"result.json").read_text())["maximum_gap"]for k in SH_FOLDS)))
def plan():
    verify_graph("jxomxaxis",True)
    q={node(a,k,s):Task("mx_jxshared.py",("fit",a,k,s),files=SH_FILES,gpu=1700)
       for s in OMX_SEEDS for a in SH_FOLDS for k in SH_NN}
    for a in SH_FOLDS:
        q["test_"+a]=Task("mx_jxshared.py",("test",a),tuple(node(a,k,s)for k in SH_NN for s in OMX_SEEDS))
    q["summary"]=Task("mx_jxshared.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="fit":fit(sys.argv[2],sys.argv[3],int(sys.argv[4]),out)
    elif op=="test":estimate(sys.argv[2],out)
    else:final(out)
