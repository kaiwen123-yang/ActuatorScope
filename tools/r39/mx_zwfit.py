"""Learn a transferable response and a common direction from the signed training fold."""
import numpy as np,os,sys,time
from pathlib import Path
from kv_learn import setup,optimize,tensors,save,torch
from zw_data import WF,sample,stats_for,design,files
from zw_model import Decision
from mx_flow import DIR,result,Task,verify
MODES=("joint","forecast","nocross","direct","recurrent","equal")
SEEDS=(53201,53202,53203)
FF=WF+("zw_model.py","mx_zwfit.py")
def key(k,j):return k+str(j)
def fit(k,j,out,steps=2300,n=432):
    setup(j);tm=time.perf_counter()
    f,y=sample("fit",n,k=="equal")
    scale=stats_for(f);x=design(f,scale);model=Decision(k)
    log=optimize(model,(*x,*y),steps,32,j)
    assert np.isfinite(log).all()and log[:,0].max()<100.
    model.cpu().eval()
    with torch.no_grad():
        t=tensors([v[:4]for v in x],"cpu")
        a=model(*t);w=[z.clone()for z in t]
        for value in w:value[:,1]+=.5
        b=model(*w)
        gap=max(float(abs(q[:,0]-v[:,0]).max())for q,v in zip(a,b))
        early=float(a[0][...,:12].abs().max())
        assert max(gap,early)<1.e-6
    meta=dict(mode=k,init=j,steps=steps,train=n,elapsed=time.perf_counter()-tm,
                final=float(log[-50:,0].mean()),other=gap,forbidden=early)
    if out:
        torch.save(model.state_dict(),out/"net.pt");save(out/"stat.npz",**scale);save(out/"loss.npz",log=log)
        result(meta)
    return model,scale,meta
@torch.no_grad()
def proposed(f,models,device="cpu"):
    x=tensors(design(f,models[0][1]),device);z=[m(*x)for m,s in models]
    v,g,p=[torch.stack(q).mean(0).cpu().numpy().astype(float)for q in zip(*z)]
    n=np.maximum(.03,np.linalg.norm(v,axis=-1,keepdims=True))
    v=v/n
    c=(f["L"]@v[...,None])[...,0]
    assert np.isfinite(c).all()and not c[...,:12].any()
    return dict(v=v,g=g,p=p,c=c)
def load(k,dev="cpu"):
    a=[]
    for j in SEEDS:
        p=verify(DIR/"zwfit"/key(k,j));m=Decision(k)
        m.load_state_dict(torch.load(p/"net.pt",map_location="cpu",weights_only=True))
        a.append((m.eval().to(dev),dict(np.load(p/"stat.npz"))))
    return a
def plan():
    f=FF+files("fit")
    return {key(k,j):Task("mx_zwfit.py",(k,j),files=f,gpu=7000)for j in SEEDS for k in MODES}
if __name__=="__main__":fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
