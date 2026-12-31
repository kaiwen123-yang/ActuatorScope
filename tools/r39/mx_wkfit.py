"""Train only on commanded, non-duplicate physical candidates in the four registered development roots."""
from wk_value import *
import time
STEPS=1800
def key(k,j):return k+str(j)
def stats_check(m,data):
    args=tensors([a[:2]for a in data[:7]],"cpu")
    with torch.no_grad():
        base=m(*args)
        solo=m(*(v[:,:1]for v in args[:-1]),args[-1][:,:1,:1])
        another=list(args);another[-1]=another[-1].clone()
        another[-1][:,:,1:]*=-.65
        other=m(*another)
        gap=max(float(abs(a[:,:,:1]-b[:,:,:1]).max())for a,b in zip(base,other))
        single=max(float((abs(a[:,:1,:1]-b)/(1.+abs(b))).max())for a,b in zip(base,solo))
    assert gap<1.e-5 and single<1.e-4
    return gap,single
def learn(k,j,out=None,steps=STEPS,dataset=None):
    t=time.perf_counter();setup(j)
    d,y=records("fit")if dataset is None else dataset
    s=scales(d,y);m=Finite(k,s);v=(*design(d,s),*targets(d,y))
    log=optimize(m,v,steps,12,j)
    assert np.isfinite(log).all()and abs(log[:,0]).max()<20.
    m.cpu().eval();same,solo=stats_check(m,v)
    info=dict(kind=k,seed=j,n=len(d["weight"]),steps=steps,begin=float(log[:20,0].mean()),end=float(log[-20:,0].mean()),
            seconds=time.perf_counter()-t,sibling=same,one=solo,peak_mb=torch.cuda.max_memory_allocated()/1.e6)
    if out is not None:
        torch.save(m.state_dict(),out/"weights.pt")
        np.savez(out/"stats.npz",**s);np.savez(out/"loss.npz",trace=log);result(info)
    return info
def load(k,device="cpu"):
    models=[]
    for j in SEEDS:
        p=verify(DIR/"wkfit"/key(k,j));s=dict(np.load(p/"stats.npz"))
        m=Finite(k,s);m.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        models.append((m.to(device).eval().requires_grad_(False),s))
    return models
def plan():
    f=F+pins("fit")+("mx_wkfit.py",)
    q={key(k,j):Task("mx_wkfit.py",(k,j),files=f,gpu=6300)for j in SEEDS for k in KINDS}
    q["summary"]=Task("mx_wkfit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(key(k,j))/"result.json").read_text())for k in KINDS for j in SEEDS]
        export(out/"training.csv",v)
        result(dict(runs=len(v),steps=sum(q["steps"]for q in v),sibling=max(q["sibling"]for q in v),
             one=max(q["one"]for q in v),peak_mb=max(q["peak_mb"]for q in v)))
    else:learn(sys.argv[1],int(sys.argv[2]),out)
