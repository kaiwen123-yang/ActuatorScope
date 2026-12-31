"""Fit all six state estimators on identical parents and audit both causal readout clocks."""
from wo_filter import KINDS,SEEDS,F,sources,data,labels,features,scales,design,Filter,torch,np,nn,tensors,DIR,verify
from mx_flow import Task,result,dep
from qx_stats import export
from pathlib import Path
from kv_learn import optimize,setup
import sys,os,time,json
STEPS=2100
def key(k,j):return k+str(j)
@torch.no_grad()
def inspect(model,x):
    args=tensors([q[:2]for q in x],"cpu")
    y=model(*args)
    other=[v.clone()for v in args]
    for a in other:
        a[:,1]+=.07;a[:,0,1:]+=.11
    sibling=float(abs(model(*other)[:,0,0]-y[:,0,0]).max())
    future=[v.clone()for v in args]
    for a in future:a[:,:,:,30:]+=.123
    ahead=float(abs(model(*future)[:,:,:,:30]-y[:,:,:,:30]).max())
    issued=[v.clone()for v in args];issued[2][:,:,:,30]+=.22
    instant=float(abs(model(*issued)[:,:,:,30,:13]-y[:,:,:,30,:13]).max())
    state=None;values=[]
    for k in range(64):
        u,state=model.step(*(a[:,0,0,k:k+1]for a in args),state=state);values.append(u)
    gap=float(abs(torch.cat(values,1)-y[:,0,0]).max())
    assert max(sibling,ahead,instant)<1.e-6 and gap<2.e-5,(sibling,ahead,instant,gap)
    return dict(sibling=sibling,future=ahead,instant=instant,step_gap=gap)
def train(k,j,out=None,steps=STEPS,n=360):
    setup(j);begin=time.perf_counter()
    x=features({a:v[:n]for a,v in data("fit").items()})
    y=labels("fit")[:n];s=scales(x,y);v=design(x,s)
    net=Filter(k,s);log=optimize(net,(*v,y),steps,8,j)
    assert np.isfinite(log).all()and log[:,0].max()<100.
    net.cpu().eval()
    details=dict(mode=k,seed=j,steps=steps,n=n,first=float(log[:32,0].mean()),last=float(log[-32:,0].mean()),
             peak_mb=torch.cuda.max_memory_allocated()/1.e6,**inspect(net,v),seconds=time.perf_counter()-begin)
    if out is not None:
        torch.save(net.state_dict(),out/"model.pt")
        np.savez(out/"spec.npz",**s);np.savez(out/"trace.npz",trace=log);result(details)
    return details
def load(k,device="cpu"):
    nets=[]
    for j in SEEDS:
        p=verify(DIR/"wofit"/key(k,j));s=dict(np.load(p/"spec.npz"));m=Filter(k,s)
        m.load_state_dict(torch.load(p/"model.pt",map_location="cpu",weights_only=True))
        nets.append((m.eval().to(device),s))
    return nets
def plan():
    f=F+sources("fit")+("mx_wofit.py",)
    q={key(k,j):Task("mx_wofit.py",(k,j),files=f,gpu=6800)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_wofit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(k,j))/"result.json").read_text())for k in KINDS for j in SEEDS]
        export(out/"training.csv",rows)
        result(dict(runs=len(rows),steps=sum(v["steps"]for v in rows),
             **{k:max(v[k]for v in rows)for k in ("sibling","future","instant","step_gap","peak_mb")}))
    else:train(sys.argv[1],int(sys.argv[2]),out)
