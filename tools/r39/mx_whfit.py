"""Paired training, separately frozen synthetic-scenario prediction, and oracle diagnostics are distinct stages."""
import numpy as np,os,sys,json,time
from pathlib import Path
from wh_joint import FeedbackField,KINDS,SEEDS,HFILES,refs,parts,load_training,torch,design
from kv_learn import setup,optimize,tensors,save
from mx_flow import Task,result,verify,dep,DIR
from qx_stats import export
def name(k,j):return k+str(j)
FIT=HFILES+refs("fit")+parts("fit")+("mx_whfit.py",DIR/"whprop/summary/done.json")
def fit(k,j,out):
    t=time.perf_counter();setup(j)
    values,s=load_training()
    m=FeedbackField(k)
    trace=optimize(m,values,2800,32,j)
    assert np.isfinite(trace).all()and trace[:,0].max()<10.
    m.cpu().eval()
    with torch.no_grad():
        args=tensors([v[:3]for v in values[:-2]],"cpu")
        a=m(*args)
        q=[v.clone()for v in args]
        for v in q:v[:,1]+=.35
        v=q[-1];v[:,:,1:]*=-1.
        b=m(*q)
        gap=float(abs(a[:,0,0]-b[:,0,0]).max())
        alone=m(*(x[:,:1].contiguous()for x in args[:-1]),args[-1][:,:1,:1].contiguous())
        subset=float(abs(a[:,:1,:1]-alone).max())
        assert max(gap,subset)<1.e-5
    torch.save(m.state_dict(),out/"weights.pt")
    save(out/"scale.npz",**s);save(out/"trace.npz",loss=trace)
    result(dict(kind=k,seed=j,n=432,steps=len(trace),start=float(trace[:40,0].mean()),end=float(trace[-40:,0].mean()),
                memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-t,gap=gap,subset=subset))
def load(k,device="cpu"):
    nets=[]
    for j in SEEDS:
        p=verify(DIR/"whfit"/name(k,j));net=FeedbackField(k)
        net.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        nets.append((net.to(device).eval(),dict(np.load(p/"scale.npz"))))
    return nets
@torch.no_grad()
def predict(d,F,nets,device="cpu",average=False):
    x=tensors((*design(d,nets[0][1]),F),device)
    p=torch.stack([m(*x)for m,s in nets])
    y=p.mean(0)if average else p.permute(1,2,0,3,4,5).flatten(2,3)
    return y.cpu().numpy().astype(float)
def summary(out):
    rows=[json.loads((dep(name(k,j))/"result.json").read_text())for j in SEEDS for k in KINDS]
    export(out/"training.csv",rows)
    result(dict(fits=len(rows),steps=sum(q["steps"]for q in rows),gap=max(max(q["gap"],q["subset"])for q in rows)))
def plan():
    q={name(k,j):Task("mx_whfit.py",(k,j),files=FIT,gpu=5100)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_whfit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary(out)
    else:fit(sys.argv[1],int(sys.argv[2]),out)
