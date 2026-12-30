"""Compute comparable per-record metrics on official OMX validation. No missing force becomes a measured zero."""
from jx_omx import *
import os,sys
import torch
from mx_jxomxfit2 import parent
from mx_jxofficial import BLOBS
OMX_SFILES=OMX_FILES+("mx_jxomxfit.py","mx_jxomxfit2.py","mx_jxofficial.py",
   TOP/"experiments/r39/omx_records.csv",DIR/"jxomxfit2/summary/done.json",DIR/"jxofficial/official/done.json")
AUTHOR="NeuralActuator"
FIELDS=("vector_rmse_N","component_mae_N","magnitude_rmse_N","mean_norm_N","p95_norm_N",
        "force_above1_rmse_N","false_high_fraction","free_rms_N","MAE_x_N","MAE_y_N","MAE_z_N")
def metric(y,p,f):
    assert len(p)==len(f)==len(y)and np.isfinite(p).all()and np.isfinite(y).all()and not (y==-999).any()
    err=np.linalg.norm(y-p,axis=1)
    rms=lambda v:np.sqrt(np.sum(np.square(v))/len(v))
    a=np.linalg.norm(y,axis=1);b=np.linalg.norm(p,axis=1)
    use=a>1.
    return np.r_[rms(y-p),np.abs(y-p).mean(),rms(a-b),err.mean(),np.quantile(err,.95),
               rms(err[use]),(np.linalg.norm(f,axis=1)>1.).mean(),rms(f),np.abs(y-p).mean(0)]
def linear_omx(train,labels,dev):
    z,stats=center(mapped(train))
    def regress(d,x):
        v=nine(d,x)
        return np.column_stack((np.ones(len(x)),v[:,-1],v.mean(1),v[:,-1]-v[:,0])).astype(float)
    a=regress(train,z);test=regress(dev,center(mapped(dev),stats)[0])
    y=labels["force"].copy();y[labels["free"]]=0.
    weights=np.where(labels["free"],.35,1.)/np.bincount(train["rec"])[train["rec"]]
    w=(a.T*weights)
    coef=np.linalg.solve(w@a+.002*weights.sum()*np.eye(a.shape[1]),w@y)
    return test@coef

def grade(out):
    train,yt=get_split("train");data,truth=get_split("dev")
    id0=data["rec"];files=manifest()
    fixed={AUTHOR:np.load(verify(DIR/"jxofficial/official")/"prediction.npz")["force"][None],
           "ridge":linear_omx(train,yt,data)[None],"zero":np.zeros((1,len(id0),3))}
    for k in OO:
        q=np.load(verify(DIR/"jxomxfit2"/k)/"estimate.npz")["force"]
        fixed[k]=q
    audit=[]
    # Check identity of network parameters from the first run that failed on metadata export only.
    previous=DIR/"jxomxfit"
    if previous.exists():
        assert json.loads((previous/"state.json").read_text())["state"]=="failed"
        for k in OO:
            for s in OMX_SEEDS:
                name=parent.jx_name(k,s)
                old=previous/name/"run001/out/model.pt"
                fresh=verify(DIR/"jxomxfit2"/name)/"model.pt"
                def unpack(p):return torch.load(p,map_location="cpu",weights_only=True)
                a,b=unpack(old),unpack(fresh)
                assert a.keys()==b.keys()
                audit.append(max(float(abs(a[n]-b[n]).max())for n in a))
    trials=[];byrecord=[];summary=[];compare=[]
    for window in ("official_stream","shared_legacy"):
        tab={}
        for m,arr in fixed.items():
            scores=[]
            for i in range(96,102):
                contact=np.flatnonzero(id0==i)
                free=np.flatnonzero(id0==i+6)
                name=files[i].split("/")[-3]
                assert len(contact)==len(free)and files[i+6].split("/")[-3]==name+"_ref"
                assert not truth["free"][contact].any()and truth["free"][free].all()
                if window=="shared_legacy":contact=contact[11:-5];free=free[11:-5]
                y=truth["force"][contact];assert not np.any(y==-999)
                values=[]
                for s,p in enumerate(arr):
                    v=metric(y,p[contact].astype(float),p[free].astype(float))
                    assert len(v)==len(FIELDS)and np.isfinite(v).all()
                    values.append(v)
                    trials.append(dict(window=window,method=m,seed=OMX_SEEDS[s]if m in OO else 0,
                               direction=name,n=len(y),**dict(zip(FIELDS,v))))
                v=np.mean(values,0);scores.append(v)
                byrecord.append(dict(window=window,method=m,direction=name,n=len(y),**dict(zip(FIELDS,v))))
            tab[m]=np.stack(scores)
        for m,v in tab.items():
            summary.append(dict(window=window,method=m,records=len(v),**dict(zip(FIELDS,v.mean(0)))))
            for ref in (AUTHOR,"informed","ridge"):
                if m==ref:continue
                for j,k in enumerate(FIELDS[:8]):
                    diff=v[:,j]-tab[ref][:,j]
                    loo=(diff.sum()-diff)/(len(diff)-1)
                    compare.append(dict(window=window,method=m,reference=ref,metric=k,n=len(diff),
                                     mean_diff=diff.mean(),min_diff=diff.min(),max_diff=diff.max(),
                                     lower=int(sum(diff<0.)),loo_min=loo.min(),loo_max=loo.max()))
        if window=="shared_legacy":
            older=list(csv.DictReader((TOP/"experiments/r39/omx_records.csv").open()))
            for m in ("nn_both","history_torque","free_mean","zero"):
                rows=[a for a in older if a["panel"]=="validation"and a["model"]==m]
                assert len(rows)==6 and sum(int(a["n"])for a in rows)==3538
                if m=="zero":
                    for r in rows:
                        entry=next(a for a in byrecord if a["method"]==m and a["window"]==window and a["direction"]==r["direction"])
                        assert float(abs(entry["vector_rmse_N"]-float(r["rms_N"])))<1.e-5
    for k,d in (("summary",summary),("by_record",byrecord),("trials",trials),("pairs",compare)):
        export(out/(k+".csv"),d)
    result(dict(frames=3634,matched=3538,ref_frames=3634,records=6,unlabeled_records=6,models=list(fixed),
       checks_prior=len(audit),max_parameter_deviation=max(audit,default=None),source=PIN))

def plan():
    for k in ("jxofficial","jxomxfit2"):verify_graph(k,True)
    return {"summary":Task("mx_jxomxscore.py",("summary",),files=OMX_SFILES)}
if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
