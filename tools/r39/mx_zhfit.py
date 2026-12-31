"""Train candidate-independent forecasts and rank them by their within-parent control consequences."""
from zh_choice import *
from mx_flow import Task,result
from pathlib import Path
import os,sys,time
SEEDS=(58001,58002,58003)
KINDS=("paired","marginal","nocross","nocost","recurrent","flat")
STEPS=2200
FF=HF+("mx_zhfit.py",)
def tag(k,s):return k+str(s)
@torch.no_grad()
def verify_contract(net,arr):
    inputs=tensors([q[:3]for q in arr],"cpu")
    out=net(*inputs)
    assert all(torch.isfinite(v).all()for v in out)
    def diff(v):return float(abs(v).max())
    zero=diff(out[1][:,:,0])
    z=[a.clone()for a in inputs]
    for a in z:a[:,1]+=.5
    separate=max(diff(a[:,0]-b[:,0])for a,b in zip(out,net(*z)))
    z=[a.clone()for a in inputs]
    for a in z[3:]:a[:,:,3:]+=.35
    other=max(diff(a[:,:,:3]-b[:,:,:3])for a,b in zip(out[1:],net(*z)[1:]))
    z=[a.clone()for a in inputs]
    for t in range(3,len(z)):z[t]=z[t].flip(2)
    perm=max(diff(a.flip(2)-b)for a,b in zip(out[1:],net(*z)[1:]))
    assert max(zero,separate,other,perm)<1.e-5
    return dict(zero=zero,mechanism=separate,sibling=other,permutation=perm)
def fit(k,j,out=None,data=None,steps=STEPS):
    start=time.perf_counter();setup(j)
    x,y=read("fit")if data is None else data;s=scales(x,y)
    model=Compare(k);a=design(x,s)
    loss=optimize(model,(*a,*labels(x,y,s)),steps,20,j)
    assert np.isfinite(loss).all()
    model.cpu().eval();status=verify_contract(model,a)
    row=dict(kind=k,j=j,parents=len(x["h"]),steps=len(loss),**status,
           final=float(loss[-50:,0].mean()),memory_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start)
    if out:
        torch.save(model.state_dict(),out/"weights.pt");save(out/"spec.npz",**s);save(out/"log.npz",loss=loss)
        result(row)
    return row
def load(k,dev="cpu"):
    models=[]
    for j in SEEDS:
        root=verify(DIR/"zhfit"/tag(k,j));m=Compare(k)
        m.load_state_dict(torch.load(root/"weights.pt",weights_only=True,map_location="cpu"))
        models.append((m.to(dev).eval(),dict(np.load(root/"spec.npz"))))
    return models
def plan():
    f=FF+sources("fit")
    return {tag(k,j):Task("mx_zhfit.py",(k,j),files=f,gpu=10500)for j in SEEDS for k in KINDS}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
