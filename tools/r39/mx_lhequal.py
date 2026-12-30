"""NAD development-only resplit. The same six component count for joint-local, global and blended estimators."""
import mx_kvomx as src
import mx_jxshared as local
from mx_kvlocal import History
from mx_kvblend import uncertainty
from mx_jxomxscore import FIELDS,metric
from jx_omx import get_split,mapped,nine,save,manifest
from mx_flow import Task,DIR,verify_graph,dep,result
from base39 import export
from pathlib import Path
import numpy as np,torch,json,sys,os
FOLDS=("all","x","y","z")
SEEDS=tuple(range(44301,44307))
MODES=("hybrid","limited")
ORIGINAL=src.Shared
def records(fold,dev=False):
    x,y=get_split("train")
    names=manifest()[:96]
    sel=[]
    for j,n in enumerate(names):
        p=n.split("/");axis=p[-3].split("_")[1];k=int(p[-1].split(".")[0])
        assert 1<=k<=8 and j%8==k-1
        if (dev and k>6 and (fold=="all"or axis==fold))or(not dev and k<=6 and axis!=fold):sel.append(j)
    assert len(sel)==((24 if fold=="all"else 8)if dev else(72 if fold=="all"else 48))
    keep=np.isin(x["rec"],sel)
    d={k:v[keep]for k,v in x.items()};d["rec"]=np.searchsorted(sel,d["rec"])
    return d,{k:v[keep]for k,v in y.items()},sel
def inner(fold):return records("all"if fold=="keep"else fold)[:2]
def data(fold):
    local.selected=inner
    return local.train_data("keep"if fold=="all"else fold)
def fit(fold,k,s,out):
    src.train_data=data
    src.Shared=ORIGINAL if k=="hybrid"else History
    src.fit(fold,k,s,out)
def job(fold,k,s):return f"{fold}_{k}_{s}"
@torch.no_grad()
def predict(fold,out):
    src.setup(44300)
    train,t,ids=records(fold)
    dev,_,kept=records(fold,True)
    assert set(ids).isdisjoint(kept)
    preds={};spreads=[]
    for k in MODES:
        coll=[]
        for s in SEEDS:
            p=dep(job(fold,k,s))
            with np.load(p/"stats.npz")as q:
                net=(ORIGINAL if k=="hybrid"else History)(k,q["coef"])
                net.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True));net.eval()
                def compute(d):
                    x=src.scale(d,(q["mu"],q["sd"]))[0]
                    a=src.finite_center(mapped(d),(q["zmu"],q["zsd"]))[0]
                    vals=[torch.from_numpy(u)for u in (x,nine(d,a),d["P"])]
                    return np.vstack([net(*(v[i:i+1024]for v in vals))[0].numpy()for i in range(0,len(x),1024)])
                coll.append(compute(dev))
                if k=="hybrid"and s<=SEEDS[2]:spreads.append(compute(train))
        preds[k]=np.stack(coll)
    cutoff=float(np.quantile(uncertainty(np.stack(spreads))[~t["free"]],.90))
    assert cutoff>0.
    a=preds["hybrid"];b=preds["limited"];w=(1./(1.+.25*(uncertainty(a[:3])/cutoff)**2))[:,None]
    variants=dict(global6=a.mean(0),local6=b.mean(0),average6=.5*(a[:3].mean(0)+b[:3].mean(0)),
          gate6=w*a[:3].mean(0)+(1.-w)*b[:3].mean(0))
    save(out/"pred.npz",**variants)
    result(dict(fold=fold,training=len(ids),dev=len(kept),sigma=cutoff))
def grade(out):
    rows=[];summary=[];pairs=[]
    for group in ("represented","unseen_axis"):
        data={}
        for fold in (("all",)if group=="represented"else ("x","y","z")):
            d,t,ids=records(fold,True)
            pred=dict(np.load(dep("predict_"+fold)/"pred.npz"))
            for j,r in enumerate(ids):
                if r>=48:continue
                ix=d["rec"]==j;ref=d["rec"]==ids.index(r+48)
                assert not t["free"][ix].any()and t["free"][ref].all()
                for k,p in pred.items():
                    v=metric(t["force"][ix],p[ix].astype(float),p[ref].astype(float))
                    data.setdefault(k,[]).append(v)
                    rows.append(dict(group=group,method=k,axis="xyz"[r//16],record=r,frames=int(ix.sum()),**dict(zip(FIELDS,v))))
        for name,v in data.items():
            assert len(v)==12
            summary.append(dict(group=group,method=name,n=len(v),**dict(zip(FIELDS,np.mean(v,0)))))
            if name=="gate6":continue
            delta=np.array(data["gate6"])[:,0]-np.array(v)[:,0]
            pairs.append(dict(group=group,reference=name,n=len(delta),delta=delta.mean(),lower=int((delta<0).sum())))
    export(out/"summary.csv",summary);export(out/"detail.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(seeds=SEEDS,models=48,dev_ids=[7,8],training_ids=[1,2,3,4,5,6],
         folds=[json.loads((dep("predict_"+k)/"result.json").read_text())for k in FOLDS]))
def plan():
    verify_graph("kvblend",True)
    files=src.KFILES+("mx_kvlocal.py","mx_kvomx.py","mx_kvblend.py",DIR/"kvblend/summary/done.json")
    tasks={job(f,k,s):Task("mx_lhequal.py",("fit",f,k,s),files=files,gpu=2200)for s in SEEDS for k in MODES for f in FOLDS}
    for f in FOLDS:tasks["predict_"+f]=Task("mx_lhequal.py",("predict",f),tuple(job(f,k,s)for k in MODES for s in SEEDS))
    tasks["summary"]=Task("mx_lhequal.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":fit(sys.argv[2],sys.argv[3],int(sys.argv[4]),out)
    elif key=="predict":predict(sys.argv[2],out)
    else:grade(out)
