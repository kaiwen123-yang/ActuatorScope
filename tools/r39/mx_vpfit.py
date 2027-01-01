"""Conditional residual and increase probabilities for downstream finite actions. Fit ancestors only."""
from mx_flow import DIR,TOP,Task,dep,verify,result
from mx_vcbase import POP,tag
from mx_vfpaired import SET
from jx_state import setup
from qx_stats import export
from pathlib import Path
import numpy as np,torch,time,sys,os,json
from torch import nn
SEED=(71121,71122,71123)
KINDS=("level","intervention")
STEPS=650
F=("mx_vpfit.py","mx_vppair.py","mx_vfpaired.py","mx_vcbase.py","jx_state.py","qx_stats.py",TOP/"experiments/r39/vp_test.md",
    DIR/"vfpaired/summary/done.json")
def training(fold):return [j for j in range(144)if j//72!=fold and j%4<2]
def unit(phase,j):return DIR/phase/tag(*POP[j])
def packet(phase,subjects):
    trials=[];ids=[]
    for j in subjects:
        p=verify(unit(phase,j))
        if not(p/"trial.npz").is_file():continue
        d=dict(np.load(p/"trial.npz"));trials.append(d);ids.extend([j]*len(d["size"]))
    x={k:np.concatenate([a[k]for a in trials])for k in trials[0]}
    return x,np.array(ids)
def features(pair,pred,size,kind):
    # Source arrays are model-only. No realized cost enters any context variable.
    base=pair[:,:,0,6:];m=base.mean(1);scale=.0005+.001*abs(m)
    identity=np.broadcast_to(np.eye(24),(len(m),24,24))
    common=np.stack([np.arcsinh(m/.02),np.arcsinh(base.std(1)/scale),np.arcsinh(abs(m)/.0005)],-1)
    dv=(pair[:,:,1,6:]-base)
    u=np.concatenate((pred[:,1:,6:],dv),1)/scale[:,None]
    local=np.arcsinh(u.transpose(0,2,1))
    globalx=np.column_stack((size*1.e4,pred[:,3,:2]*1000.,local.max((1,2)),local.min((1,2)),abs(local).mean((1,2))))
    if kind=="level":local*=0;globalx*=0
    q=np.concatenate((identity,common,local,np.broadcast_to(globalx[:,None],(len(m),24,globalx.shape[-1]))),2)
    assert q.shape[1:]==(24,43)and np.isfinite(q).all()
    return q.astype("f"),scale
def labels(actual,scale):
    b=actual[:,0,6:];d=actual[:,1,6:]-b
    truth=(d[...,None]>1.e-7+b[...,None]*np.r_[0.,.01,.05]).astype("f")
    return np.concatenate((truth,np.arcsinh(d/scale)[...,None]),-1).astype("f")
class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.port=nn.Sequential(nn.Linear(43,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,4))
    def forward(self,x):
        z=self.port(x);b=z.mean(1,keepdim=True).expand_as(z)
        return self.read(torch.cat((z,b),-1))
def name(k,f,s):return k+str(f)+"r"+str(s)
def jobs():return [(k,f,s)for s in SEED for k in KINDS for f in range(2)]
def inputs(d,k):return features(d["pair"],d["pred"],d["size"],k)
def train(k,f,s,out):
    setup(s);d,ids=packet("vfpaired",training(f))
    assert (ids//72!=f).all()and (ids%4<2).all()
    x,unit_=inputs(d,k);t=labels(d["actual"],unit_)
    avg=x.mean((0,1));sd=x.std((0,1)).clip(.025)
    a=torch.as_tensor(((x-avg)/sd).clip(-8,8),device="cuda");b=torch.as_tensor(t,device="cuda")
    w=torch.as_tensor(1./np.bincount(ids)[ids],dtype=torch.float32,device="cuda")
    net=Risk().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    logs=[];start=time.monotonic()
    for j in range(STEPS):
        pred=net(a);ce=nn.functional.binary_cross_entropy_with_logits(pred[...,:3],b[...,:3],reduction="none")
        shift=nn.functional.smooth_l1_loss(pred[...,3],b[...,3],reduction="none")
        loss=((ce.mean((1,2))+.18*shift.mean(1))*w).sum()/w.sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();logs.append(loss.detach())
    q=torch.stack(logs).cpu().numpy();assert np.isfinite(q).all()
    torch.save(net.cpu().state_dict(),out/"risk.pt")
    np.savez(out/"training.npz",loss=q,mean=avg,sd=sd)
    result(dict(kind=k,fold=f,seed=s,parents=len(set(ids)),pairs=len(ids),steps=len(q),last=q[-20:].mean().item(),seconds=time.monotonic()-start))
def plan():
    q={name(k,f,s):Task("mx_vpfit.py",(k,f,s),files=F+tuple(unit("vfpaired",j)/"done.json"for j in training(f)),gpu=1300)for k,f,s in jobs()}
    q["summary"]=Task("mx_vpfit.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(name(*z))/"result.json").read_text())for z in jobs()]
        export(out/"training.csv",rows);result(dict(runs=len(rows),steps=sum(q["steps"]for q in rows)))
    else:train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),out)
