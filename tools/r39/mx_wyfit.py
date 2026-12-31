"""Train matched wire/plant splits. The observed commands carry their original physical units."""
from mx_wykernel import S,N,DIR,json,os,sys,np,batches,Path,Task,result,dep,verify,GROUP,export
from mx_ztfit import (setup,torch,scales,optimize,save,tensors,target,encode,supervision,timed_trace,
                     design,inputs_for,FIT,checks,time)
from wy_model import WireMap,KINDS
SEEDS=(64801,64802,64803)
STEPS=2400
F=tuple(dict.fromkeys(S+FIT+("wy_model.py","mx_wyfit.py",DIR/"wykernel/summary/done.json")))
def name(k,j):return k+str(j)
def rows(k,num=None):
    if num is None:num=GROUP[k][1]
    assert num%N==0
    return batches(k)[:num//N]
def sources(k):return inputs_for(k)+tuple(DIR/"wykernel"/t/"done.json"for t in rows(k))
def read(k,num=None):
    z=[]
    for t in rows(k,num):
        with np.load(verify(DIR/"wykernel"/t)/"transport.npz")as v:z.append(v["K"])
    return np.concatenate(z)
def inputs(x,s,K):
    args=design(x,s)
    # Prefix squared energies stay last for the shared counterfactual checks. K is signed.
    return (*args[:-1],K,args[-1])
def train(k,j,out,steps=STEPS,n=432,K=None):
    start=time.perf_counter();setup(j);d,t=timed_trace("fit",n)
    x=encode(d);y=supervision(t);del d,t
    if K is None:K=read("fit",n)
    assert K.shape==(n,2,39,43,234)and np.isfinite(K).all()
    s=scales(x,y);v=inputs(x,s,K)
    model=WireMap(k,s);log=optimize(model,(*v,*target(y)),steps,16,j)
    assert np.isfinite(log).all()and log[:,0].max()<500.
    model.cpu().eval()
    meta=dict(kind=k,seed=j,n=n,steps=steps,start=float(log[:40,0].mean()),end=float(log[-40:,0].mean()),
            memory_mb=torch.cuda.max_memory_allocated()/1.e6,**checks(model,v),seconds=time.perf_counter()-start)
    if out is not None:
        torch.save(model.state_dict(),out/"net.pt")
        save(out/"spec.npz",**s);save(out/"trace.npz",trace=log);result(meta)
    return model,s,meta
def load(k,device="cpu"):
    q=[]
    for seed in SEEDS:
        root=verify(DIR/"wyfit"/name(k,seed))
        s=dict(np.load(root/"spec.npz"));net=WireMap(k,s)
        net.load_state_dict(torch.load(root/"net.pt",map_location="cpu",weights_only=True))
        q.append((net.to(device).eval(),s))
    return q
@torch.no_grad()
def predict(d,K,models,device="cpu",full=True,chunk=12):
    rows=[]
    for i in range(0,len(K),chunk):
        s=slice(i,i+chunk)
        e={k:q[s]for k,q in d.items()}
        args=tensors(inputs(e,models[0][1],K[s]),device)
        stack=[m(*args)for m,spec in models];out={}
        for j,f in enumerate(("z","W","G","sd","prob")):
            if not full and f in ("z","W"):continue
            values=torch.stack([w[j]for w in stack])
            out[f]=values.mean(0).cpu().numpy()
            if f=="G":out["spread"]=values.std(0,unbiased=False).cpu().numpy()
        assert all(np.isfinite(t).all()for t in out.values())
        rows.append(out)
    return {k:np.concatenate([v[k]for v in rows])for k in rows[0]}
def plan():
    s=F+sources("fit")
    a={name(k,j):Task("mx_wyfit.py",(k,j),files=s,gpu=12500)for j in SEEDS for k in KINDS}
    a["summary"]=Task("mx_wyfit.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(name(k,j))/"result.json").read_text())for k in KINDS for j in SEEDS]
        export(out/"training.csv",v)
        result(dict(runs=len(v),steps=sum(z["steps"]for z in v),peak_mb=max(z["memory_mb"]for z in v),
                  checks=max(z[f]for z in v for f in ("other","early","leak","prob"))))
    else:train(sys.argv[1],int(sys.argv[2]),out)
