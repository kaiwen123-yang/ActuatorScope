"""Causal teacher evaluation. Swapping the sensor suffix between futures is an offline diagnostic only."""
from mx_zyfit import *
from mx_flow import dep
from qx_stats import export
from pathlib import Path
GG=FF+("mx_zygrade.py","qx_stats.py")+tuple(DIR/"zyfit"/label(k,j)/"done.json"for k in MODES for j in INIT)
@torch.no_grad()
def infer(models,x,obs):
    u=[];g=[]
    for m,s in models:
        a,b,_=m(*tensors(encode(x,obs,s),"cuda"))
        u.append(a.cpu().numpy());g.append(b.cpu().numpy())
    return np.mean(u,0).astype(float),np.mean(g,0).astype(float)
def one(k,out):
    setup(55301);nets=load(k,"cuda")
    for part in ("cal","dev"):
        # Only the recorded causal prefix of each knot can influence its coefficient.
        x,obs,_=read(part,k=="equal")
        a,g=infer(nets,x,obs)
        v=obs.copy();v[:,:,:,10:]+=np.random.default_rng(5517).normal(size=v[:,:,:,10:].shape)*.1
        alt,_=infer(nets,x,v)
        assert abs(a[...,:30]-alt[...,:30]).max()<1.e-6
        np.savez(out/(part+".npz"),a=a,g=g)
    result(dict(method=k))
def tab(u,g,teacher):
    y,active=teacher
    slope=(y*u[...,None,:]).sum(-1)
    violation=(slope>0)&(active>0)
    force=(slope[...,:2]<-1.e-7).all((2,3))
    ok=force&~violation.any((2,3))
    err=(((g-y)**2).sum(-1)*active).sum((1,2,3))/active.sum((1,2,3)).clip(1.)
    spread=np.linalg.norm(u[:,:,0]-u[:,:,1],axis=-1)
    return dict(force=int(force.sum()),direction=int(ok.sum()),paired=int(ok.all(-1).sum()),
       harmful=violation.sum(-1).mean(),energy=np.linalg.norm(u,axis=-1).mean(),reaction=spread.mean(),
       estimate=err.mean(),force_projection=-slope[...,:2].mean()),ok,violation.sum(-1).mean((1,2))
def aggregate(out):
    rows=[];pairs=[];train=[]
    for k in MODES:
        for seed in INIT:
            train.append(json.loads((verify(DIR/"zyfit"/label(k,seed))/"result.json").read_text()))
    for split in ("cal","dev"):
        _,_,a=read(split);_,_,b=read(split,True);n=len(a[0])
        designs={}
        for k in MODES:
            d=dict(np.load(dep(k)/(split+".npz")))
            designs[k]=d
            if k=="closed":designs["swap"]={q:v[:,:,::-1]for q,v in d.items()}
        for group,ix in (("all",np.arange(n)),("new",np.flatnonzero(np.arange(n)%4>=2))):
            if group=="new"and split!="dev":continue
            metrics={}
            for k,d in designs.items():
                teacher=b if k=="equal"else a
                z,good,harm=tab(d["a"][ix],d["g"][ix],tuple(v[ix]for v in teacher))
                rows.append(dict(split=split,group=group,model=k,parents=len(ix),arms=2*len(ix),**z))
                metrics[k]=np.column_stack([good.mean(-1),harm])
            w=np.random.default_rng(55317).multinomial(len(ix),np.full(len(ix),1./len(ix)),size=16000)/len(ix)
            for k,val in metrics.items():
                if k=="closed":continue
                delta=metrics["closed"]-val;lo,hi=np.quantile(w@delta,[.025,.975],0)
                for j,key in enumerate(("direction","harmful")):
                    pairs.append(dict(split=split,group=group,ref=k,n=len(ix),metric=key,
                                     delta=delta[:,j].mean(),low=lo[j],high=hi[j]))
    export(out/"feedback.csv",rows);export(out/"pairs.csv",pairs);export(out/"training.csv",train)
    result(dict(training=len(train),steps=sum(t["steps"]for t in train),rows=len(rows)))
def plan():
    req=GG+sources("cal")+sources("dev")
    tasks={k:Task("mx_zygrade.py",(k,),files=req,gpu=4300)for k in MODES}
    tasks["summary"]=Task("mx_zygrade.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":aggregate(out)
    else:one(sys.argv[1],out)
