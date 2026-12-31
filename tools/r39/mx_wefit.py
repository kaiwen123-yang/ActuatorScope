"""Four noisy packets, state and centered counterfactual metrics. No split is mixed by branch or observation."""
from we_bank import DIR,verify,result,Task,dep,export,F,FOLDS,torch
from we_network import MODES,Posterior,normalize,applied
from kv_learn import setup,optimize,tensors,save
from pathlib import Path
import os,sys,json,time,numpy as np
SEEDS=(62931,62932,62933);STEPS=2600
FIT=F+("mx_wedata.py","we_network.py","mx_wefit.py","kv_learn.py","jx_state.py",DIR/"wedata/fit/done.json")
def key(k,j):return k+str(j)
def inputs(k,truth=False,n=None):
    root=verify(DIR/"wedata"/k)
    with np.load(root/"input.npz")as f:v={s:f[s][:n]for s in f.files}
    if truth:
        with np.load(root/"labels.npz")as t:v.update({s:t[s][:n]for s in t.files})
    v["settings"]=np.repeat(v["settings"][:,None],8,1)
    return {k:a.reshape(-1,*a.shape[2:])for k,a in v.items()}
def supervision(v):
    return tuple(v[k]for k in ("settings","pre","received","signals","states","hypothesis","target","metrics"))
def fit(k,j,out,n=None,steps=STEPS):
    start=time.perf_counter();setup(j)
    data=inputs("fit",True,n);s=normalize(data)
    m=Posterior(k,s)
    args=supervision(data)
    trace=optimize(m,args,steps,192,j)
    assert np.isfinite(trace).all()and trace[:,0].max()<100.
    m.cpu().eval()
    with torch.no_grad():
        a=tensors([v[:16]for v in args[:4]],"cpu")
        p=m(*a);q=[v.clone()for v in a]
        q[2][:,1:]+=.025
        change=float(abs(p[:,0]-m(*q)[:,0]).max())
        one=float(abs(p[:,:1]-m(a[0],a[1],a[2][:,:1].contiguous(),a[3])).max())
        mass=float(abs(p.sum(-1)-1.).max())
        assert max(change,one,mass)<1.e-5
    row=dict(kind=k,seed=j,steps=steps,n=len(data["pre"])//8,batch=192,first=float(trace[:40,0].mean()),
         final=float(trace[-40:,0].mean()),leak=change,alone=one,mass=mass,
         mem_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start)
    if out is not None:
        torch.save(m.state_dict(),out/"net.pt")
        save(out/"prior.npz",**s)
        save(out/"loss.npz",loss=trace);result(row)
    return row
def load(k,device="cpu"):
    models=[]
    for j in SEEDS:
        p=verify(DIR/"wefit"/key(k,j))
        m=Posterior(k,dict(np.load(p/"prior.npz")))
        m.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        models.append(m.eval().to(device))
    return models
def plan():
    jobs={key(k,s):Task("mx_wefit.py",(k,s),files=FIT,gpu=5800)for s in SEEDS for k in MODES}
    jobs["summary"]=Task("mx_wefit.py",("summary",),tuple(jobs))
    return jobs
def close(out):
    rows=[json.loads((dep(key(k,s))/"result.json").read_text())for s in SEEDS for k in MODES]
    export(out/"training.csv",rows)
    result(dict(steps=sum(v["steps"]for v in rows),runs=len(rows),gap=max(max(v["leak"],v["alone"],v["mass"])for v in rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:fit(sys.argv[1],int(sys.argv[2]),out)
