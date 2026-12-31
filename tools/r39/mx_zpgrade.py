"""Exact ZL evaluation split, plus a held-out comparison on controllers' trajectories."""
from mx_zpdecay import DF,KINDS,SEEDS,group,setup,label,torch,DIR,verify
from mx_zlgrade2 import forecast
from mx_zlgrade import evaluate,METRICS,read as oldread
from mx_zpdata import batches,SPLIT
from mx_zpseal import path,sources,SF
from zp_move import ZP_FILES
from qx_stats import export
from mx_flow import result,dep,Task
from pathlib import Path
import numpy as np,sys,json,os
BASE=("tangent","gru")
NAMES=BASE+KINDS
GF=DF+ZP_FILES+("mx_zlgrade.py","mx_zlgrade2.py","mx_zpdata.py")
def data(part,labels=False,fields=None,first=None):
    values=[]
    for key in batches(part)[:first]:
        p=verify(path(key if labels else "p"+key))
        with np.load(p/("labels.npz" if labels else "legal.npz"))as d:
            values.append({k:d[k]for k in (fields or d.files)})
    return {k:np.concatenate([q[k]for q in values])for k in values[0]}
def source(split):
    if split=="mechanism":
        return oldread("dev")
    d=data("dev",fields=["history","info","trace","move"])
    h=d["history"].reshape(-1,1,25,197)
    return dict(ports=h[...,:72].reshape(-1,1,25,6,12),past=h[...,72:],diag=d["info"].reshape(-1,1,42),
          virtual=d["trace"].reshape(-1,1,13,39,49),moves=d["move"].reshape(-1,13,39,6))
def infer(k,out):
    setup(49911);nets=group(k,"cuda")
    for sp in ("mechanism","action"):
        d=source(sp)
        v=forecast(nets,d)
        assert np.isfinite(v).all() and d["virtual"].shape==v.shape
        np.savez(out/(sp+".npz"),pred=v)
    result(dict(model=k,mechanism=72,action=96))
def close(out):
    search=[];pairs=[];rng=np.random.default_rng(49912)
    for sp in ("mechanism","action"):
        d=source(sp)
        n=72 if sp=="mechanism"else 96
        y=oldread("dev",teacher=True)["truth"]if sp=="mechanism"else data("dev",True,["truth"])["truth"]
        # For action transfer, compare both preparations and both futures as repeated views.
        cases=[("all",list(range(1,7))),("main",[1]),("small",[3])] if sp=="mechanism"else [
            ("all",list(range(1,13))),("main",[1,2,3]),("small",[4,5,6]),("capped",[7,8,9]),("high",[10,11,12])]
        modes={"physics":d["virtual"]}
        for k in NAMES:
            modes[k]=np.load(dep(k)/(sp+".npz"))["pred"]
        if sp=="action":
            # In this view paired errors iF/iI/iT/iU describe sensitivity to future noise only.
            # Do not report them as the mechanism-by-action interaction.
            y=y.reshape(n*2,2,13,39,49)
            modes={k:np.repeat(v,2,axis=1)for k,v in modes.items()}
        for window,idx in cases:
            scores={k:evaluate(v,y,idx)for k,v in modes.items()}
            keys=[j for j,name in enumerate(METRICS)if sp!="action" or not name.startswith("i")]
            for subset,ii in (("all",np.arange(n)),("seen",np.flatnonzero(np.arange(n)%4<2)),
                              ("novel",np.flatnonzero(np.arange(n)%4>=2))):
                for k,(v,counts)in scores.items():
                    m=v.reshape(n,-1,len(METRICS)).mean(1)[ii].mean(0)
                    q=counts.reshape(n,-1,4).sum(1)[ii].sum(0)
                    search.append(dict(split=sp,window=window,group=subset,model=k,n=len(ii),
                        **{name:m[t]if t in keys else ""for t,name in enumerate(METRICS)},
                        **dict(zip(("miss","rise","false","other"),q))))
            if window not in ("all","main"):continue
            a=range(n);weight=rng.multinomial(n,np.full(n,1./n),size=10000)/n
            for left in ("decay","curved"):
                for k in modes:
                    if k==left:continue
                    v=(scores[left][0]-scores[k][0]).reshape(n,-1,len(METRICS)).mean(1)
                    lo,hi=np.quantile(weight@v,[.025,.975],0)
                    for t in keys:pairs.append(dict(split=sp,window=window,left=left,ref=k,metric=METRICS[t],n=n,
                          delta=v[:,t].mean(),low=lo[t],high=hi[t]))
    history=[]
    for j in SEEDS:
        for k in KINDS:
            q=json.loads((verify(DIR/"zpdecay"/label(k,j))/"result.json").read_text())
            checks=q.pop("checks")
            history.append(dict(**q,zero=checks[0],causal=checks[1],order=checks[2],unrelated=checks[3]))
    export(out/"training.csv",history);export(out/"scores.csv",search);export(out/"pairs.csv",pairs)
    result(dict(fits=len(history),steps=sum(v["steps"]for v in history),rows=len(search),pairs=len(pairs)))
def plan():
    f=GF+tuple(DIR/"zpdecay"/label(k,j)/"done.json"for k in KINDS for j in SEEDS)
    f+=tuple(DIR/"zlfit"/label(k,j)/"done.json" for k in BASE for j in (49101,49102,49103))
    from mx_zlfit import batches as prior
    f+=SF+sources("dev")+(DIR/"zpseal/summary/done.json",)
    for g,m,mt in (("zldata",prior,"pre"),):
        f+=tuple(DIR/g/(tag+s)/"done.json"for s in m("dev")for tag in ("",mt))
    jobs={k:Task("mx_zpgrade.py",(k,),files=f,gpu=7000)for k in NAMES}
    jobs["summary"]=Task("mx_zpgrade.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:infer(sys.argv[1],out)
