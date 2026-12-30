"""Exclude both signs and unloaded references for an entire force axis during fitting.
This is a transfer diagnostic for our estimators only. No re-labelling of published weights as held-out.
"""
from jx_omx import *
from mx_jxomxfit2 import finite_center,parent
from mx_jxomxscore import metric,FIELDS
from pathlib import Path
import os,sys,torch
AX_FILES=parent.OMX_TFILES+("mx_jxomxfit.py","mx_jxomxfit2.py","mx_jxomxscore.py",
                           "mx_jxofficial.py",DIR/"jxomxscore/summary/done.json")
AXES="xyz"

def selected(axis):
    x,y=get_split("train")
    names=manifest()[:96]
    slots=np.array([i for i,r in enumerate(names)if r.split("/")[-3].split("_")[1]!=axis])
    assert len(slots)==64
    use=np.isin(x["rec"],slots)
    a={k:z[use]for k,z in x.items()}
    a["rec"]=np.searchsorted(slots,a["rec"])
    b={k:z[use]for k,z in y.items()}
    assert len(np.unique(a["rec"]))==64 and np.bincount(a["rec"]).min()>9
    return a,b

def train(axis,version,seed,out):
    def subset(part):
        assert part=="train"
        return selected(axis)
    parent.get_split=subset
    parent.center=finite_center
    parent.learn_omx(version,seed,out)

def task(axis,name,s):return "fit_"+axis+"_"+parent.jx_name(name,s)
@torch.no_grad()
def predict_heldout(axis,version,out):
    parent.setup(42200)
    names=manifest()
    ids=[i for i in range(96,108)if names[i].split("/")[-3].split("_")[1]==axis]
    d=validation_arrays()
    take=np.isin(d["rec"],ids)
    a={k:t[take]for k,t in d.items()}
    assert len(ids)==4
    estimates=[]
    for seed in OMX_SEEDS:
        p=dep(task(axis,version,seed))
        with np.load(p/"training.npz")as f:m=(f["mean"],f["std"])
        data=nine(a,finite_center(mapped(a),m)[0])
        net=parent.Head(version)
        net.load_state_dict(torch.load(p/"model.pt",map_location="cpu",weights_only=True))
        net.eval()
        y=net(torch.tensor(data),torch.tensor(a["P"]))[0].numpy()
        assert np.isfinite(y).all();estimates.append(y)
    save(out/"estimate.npz",estimate=np.stack(estimates),rec=a["rec"])
    result(dict(axis=axis,version=version,tests=ids,n_train=64))

def breakdown(y,p):
    # Stable squared norm decomposition. No angle division at zero magnitude.
    a=np.linalg.norm(y,axis=1);b=np.linalg.norm(p,axis=1)
    magnitude=(a-b)**2;angle=2*(a*b-np.sum(y*p,axis=1))
    total=np.sum((y-p)**2,axis=1)
    np.testing.assert_allclose(magnitude+angle,total,atol=1.e-9,rtol=1.e-10)
    return np.array([magnitude.mean(),angle.mean(),total.mean()])

def finish(out):
    x,y=get_split("dev");records=[];trials=[];summary=[];names=manifest()
    fields=FIELDS+("magnitude_mse_N2","direction_cost_N2","vector_mse_N2")
    for scenario in ("represented","unseen_axis"):
        for m in (("NeuralActuator",)+OO if scenario=="represented" else OO):
            allrows=[];perseed=[]
            for i in range(96,102):
                direction=names[i].split("/")[-3];axis=direction.split("_")[1]
                if scenario=="unseen_axis":
                    f=np.load(dep("pred_"+axis+"_"+m)/"estimate.npz")
                    a=f["estimate"];rid=f["rec"]
                else:
                    if m=="NeuralActuator":
                        a=np.load(verify(DIR/"jxofficial/official")/"prediction.npz")["force"][None]
                    else:a=np.load(verify(DIR/"jxomxfit2"/m)/"estimate.npz")["force"]
                    rid=x["rec"]
                truth=y["force"][x["rec"]==i]
                scores=[]
                for j,h in enumerate(a):
                    p=h[rid==i].astype(float);free=h[rid==i+6].astype(float)
                    v=np.r_[metric(truth,p,free),breakdown(truth,p)]
                    trials.append(dict(panel=scenario,method=m,axis=axis,direction=direction,n=len(truth),
                                       seed=0 if m=="NeuralActuator"else OMX_SEEDS[j],**dict(zip(fields,v))))
                    scores.append(v)
                q=np.mean(scores,0);allrows.append(q);perseed.append(np.stack(scores))
                records.append(dict(panel=scenario,method=m,direction=direction,n=len(truth),**dict(zip(fields,q))))
            table=np.array(allrows)
            avg=np.mean(perseed,0)[:,0]
            summary.append(dict(panel=scenario,method=m,n=6,min_seed=avg.min(),max_seed=avg.max(),
                                 worst_record=table[:,0].max(),**dict(zip(fields,table.mean(0)))))
    for file,values in (("seeds",trials),("records",records),("summary",summary)):export(out/(file+".csv"),values)
    fits=[json.loads((dep(task(a,k,s))/"result.json").read_text())for a in AXES for k in OO for s in OMX_SEEDS]
    assert all(t["n"]==64 for t in fits)
    result(dict(held_axes=AXES,methods=OO,train_records=64,seeds=OMX_SEEDS,training_count=len(fits),
       validation_labeled=6,independent_devices=1,original_author_weights_retrained=False))

def plan():
    verify_graph("jxomxscore",True)
    q={task(a,k,s):Task("mx_jxomxaxis.py",("train",a,k,s),files=AX_FILES,gpu=2400)
                                   for s in OMX_SEEDS for a in AXES for k in OO}
    for a in AXES:
        for k in OO:q["pred_"+a+"_"+k]=Task("mx_jxomxaxis.py",("predict",a,k),tuple(task(a,k,s)for s in OMX_SEEDS))
    q["summary"]=Task("mx_jxomxaxis.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    a=sys.argv[1];o=Path(os.environ["MX_OUT"])
    if a=="train":train(sys.argv[2],sys.argv[3],int(sys.argv[4]),o)
    elif a=="predict":predict_heldout(sys.argv[2],sys.argv[3],o)
    else:finish(o)
