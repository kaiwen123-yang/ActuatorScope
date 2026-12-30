"""Development-only confidence gate. Thresholds are fitted inside each training fold.
Evaluate frozen seed ensembles separately from the earlier mean of single-network scores.
"""
import mx_kvomx as source
from mx_kvlocal import History
from mx_flow import Task,dep,result,DIR,verify,verify_graph
from mx_kvomx import torch,np
from jx_omx import get_split,nine,mapped,manifest,save
from mx_jxomxscore import metric,FIELDS
from base39 import export
from pathlib import Path
import os,sys,json
SOURCES=source.KFILES+("mx_kvomx.py","mx_kvlocal.py",DIR/"kvlocal/summary/done.json")
def magnitude(v):return np.linalg.norm(v,axis=-1)
def uncertainty(a):
    return np.sqrt(np.mean(np.sum((a-a.mean(0))**2,-1),0))
@torch.no_grad()
def reproduce(fold,name):
    base="kvomx"if name=="hybrid"else"kvlocal"
    ctor=source.Shared if name=="hybrid"else History
    ref=verify(DIR/base/("predict_"+fold))
    original=np.load(ref/"estimates.npz")[name]
    train,t,*_=source.train_data(fold)
    valid=source.validation_arrays()
    fit=[]
    for s in source.SEEDS:
        path=verify(DIR/base/source.node(fold,name,s))
        with np.load(path/"stats.npz")as spec:
            net=ctor(name,spec["coef"])
            net.load_state_dict(torch.load(path/"state.pt",map_location="cpu",weights_only=True))
            net.eval()
            def infer(d):
                x=source.scale(d,(spec["mu"],spec["sd"]))[0]
                z=source.finite_center(mapped(d),(spec["zmu"],spec["zsd"]))[0]
                args=[torch.from_numpy(q)for q in (x,nine(d,z),d["P"])]
                return np.concatenate([net(*(a[j:j+1000]for a in args))[0].numpy()for j in range(0,len(x),1000)])
            fit.append(infer(train))
            np.testing.assert_allclose(infer(valid),original[len(fit)-1],atol=2.e-5,rtol=1.e-6)
    return np.stack(fit),original,t["free"]
def make(k,out):
    a,b,free=reproduce(k,"hybrid")
    c,d,_=reproduce(k,"limited")
    e,f,_=reproduce(k,"pooled")
    q=lambda z:float(np.quantile(z[~free],.90))
    # At the training 90th percentile the weight is 0.8, then decays for high disagreement.
    sigma=q(uncertainty(a))
    gap=q(magnitude(a.mean(0)-c.mean(0)))
    assert min(sigma,gap)>0.
    u=uncertainty(b)/sigma
    dist=magnitude(b.mean(0)-d.mean(0))/gap
    weight=lambda x:(1./(1.+.25*x*x))[:,None]
    mix=lambda w,l:w*b.mean(0)+(1.-w)*l.mean(0)
    p=dict(global_mean=b.mean(0),limited_mean=d.mean(0),pooled_mean=f.mean(0),
        average=mix(.5,d),variance=mix(weight(u),d),disagreement=mix(weight(dist),d),
        combined=mix(weight(np.maximum(u,dist)),d),pooled_gate=mix(weight(u),f))
    save(out/"pred.npz",**p)
    result(dict(fold=k,sigma=sigma,disagreement=gap,n=int((~free).sum())))
def grade(out):
    d,t=get_split("dev");ids=d["rec"]
    sources={k:dict(np.load(dep(k)/"pred.npz"))for k in source.SH_FOLDS}
    rows=[];details=[]
    for regime in ("represented","unseen_axis"):
        for name in sources["all"]:
            values=[]
            for i in range(96,102):
                axis=manifest()[i].split("/")[-3]
                key="all"if regime=="represented"else axis.split("_")[1]
                v=sources[key][name].astype(float)
                scores=metric(t["force"][ids==i],v[ids==i],v[ids==i+6])
                details.append(dict(group=regime,method=name,direction=axis,**dict(zip(FIELDS,scores))))
                values.append(scores)
            rows.append(dict(group=regime,method=name,n=6,**dict(zip(FIELDS,np.mean(values,0)))))
    export(out/"results.csv",rows);export(out/"detail.csv",details)
    result(dict(calibration=[json.loads((dep(k)/"result.json").read_text())for k in source.SH_FOLDS],seeds=source.SEEDS))
def plan():
    verify_graph("kvlocal",True);verify_graph("kvomx",True)
    tasks={k:Task("mx_kvblend.py",(k,),files=SOURCES)for k in source.SH_FOLDS}
    tasks["summary"]=Task("mx_kvblend.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":grade(out)
    else:make(key,out)
