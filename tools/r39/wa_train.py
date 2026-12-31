"""Fit uncertainty on historical development parents. See wa_protocol.md."""
from wa_fields import encode,scales,design,goals,parts,measured,SOURCES,DIR,verify,GROUP
from wa_model import NoiseField,MODES,torch
from kv_learn import setup,optimize,tensors,save
from mx_flow import Task,result,dep
from qx_stats import export
from pathlib import Path
import numpy as np
import sys,os,json,time
SEEDS=(62601,62602,62603)
BASE=SOURCES+("wa_model.py","wa_train.py","mx_wabase.py","kv_learn.py","jx_state.py")
def key(k,seed):return k+str(seed)
def panel(k,extra,n=None):
    p=verify(DIR/"wabase"/k)
    with np.load(p/"input.npz")as x:d={v:x[v][:n]for v in x.files}
    with np.load(p/"labels.npz")as x:earlier=x["theta"][:n]
    if extra:
        # Only the zero-draw ZS noise was identical across mechanism arms.
        v=goals(measured(k,n),d["L"])
        target=np.concatenate((earlier[:,:,:1],v),axis=2)
    else:target=earlier
    return d,target.astype("f")
def train(mode,seed,out,steps=3000,n=432,extra=True):
    a=time.perf_counter()
    setup(seed)
    d,Y=panel("fit",extra,n);s=scales(d);v=design(d,s);m=NoiseField(mode)
    loss=optimize(m,(*v,d["probe"],Y),steps,24,seed)
    assert np.isfinite(loss).all()and loss[:,0].max()<10.
    m.cpu().eval()
    with torch.no_grad():
        X=tensors([v[:3]for v in v],"cpu")
        q=m(*X)
        t=[a.clone()for a in X]
        for a0 in t:a0[:,1]+=.71
        swap=float(abs(m(*t)[:,0]-q[:,0]).max())
        # Independently producing a field from just one packet history gives the same result.
        single=m(*(a0[:,:1].contiguous()for a0 in X))
        alone=float(abs(single-q[:,:1]).max())
        assert max(swap,alone)<1.e-5 and torch.isfinite(q).all()
    row=dict(mode=mode,seed=seed,parents=n,options=m.size,futures=Y.shape[2],steps=steps,
             start=float(loss[:40,0].mean()),end=float(loss[-40:,0].mean()),memory_mb=torch.cuda.max_memory_allocated()/1.e6,
             swap=swap,alone=alone,seconds=time.perf_counter()-a)
    if out is not None:
        torch.save(m.state_dict(),out/"model.pt")
        save(out/"scales.npz",**s);save(out/"loss.npz",trace=loss)
        result(row)
    return row
def load(mode,device="cpu",graph="wafit",seeds=SEEDS):
    models=[]
    for seed in seeds:
        p=verify(DIR/graph/key(mode,seed))
        m=NoiseField(mode)
        m.load_state_dict(torch.load(p/"model.pt",map_location="cpu",weights_only=True))
        models.append((m.to(device).eval(),dict(np.load(p/"scales.npz"))))
    return models
@torch.no_grad()
def predict(d,models,device="cpu"):
    values=tensors(design(d,models[0][1]),device)
    return torch.cat([m(*values)for m,_ in models],dim=2).cpu().numpy().astype(float)
def fitfiles(extra):
    before=(DIR/"wabase"/"fit"/"done.json",)
    return BASE+before+(parts("fit",True)if extra else ())
def runplan(script,seeds,extra):
    f=fitfiles(extra)
    tasks={key(k,j):Task(script,(k,j),files=f,gpu=5000)for j in seeds for k in MODES}
    tasks["summary"]=Task(script,("summary",),tuple(tasks))
    return tasks
def tally(seeds,out):
    rows=[json.loads((dep(key(k,j))/"result.json").read_text())for j in seeds for k in MODES]
    export(out/"training.csv",rows)
    result(dict(runs=len(rows),steps=sum(v["steps"]for v in rows),gap=max(max(v["alone"],v["swap"])for v in rows)))
def cli(seeds,extra=True):
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":tally(seeds,out)
    elif extra:train(sys.argv[1],int(sys.argv[2]),out)
    else:train(sys.argv[1],int(sys.argv[2]),out,steps=750,n=144,extra=False)
