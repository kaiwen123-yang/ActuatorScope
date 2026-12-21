"""Recorded panels: future 200 ms amplitude and separate measured drive channels. No actuation."""
import argparse,json
from pathlib import Path
import numpy as np
import p11_public as p11
from public11 import panel
from p26_public_score import inputs,RES,sha
from p19_bench import store_json

AUX={"pace":("current_q",1),"omx":("current",0),"franka":("tau",0),"kr300":("tau_meas",0),
     "xl330":("load",1),"sts":("load",1),"so101":("load",0)}


def peak(raw,ds,win):
    # Score recorded samples strictly later than the cut and through +200 ms.
    n=raw.q.shape[1]
    start=AUX[ds][1]
    keep=np.r_[np.diff(raw.t)>0,True]
    t=raw.t[keep];cl=np.rint((t-t[0])*1.e9).astype(np.int64)
    a=raw.aux[keep,start:start+n]
    assert a.shape[1]==n
    j=np.searchsorted(cl,160000000);rows=[]
    while j<len(cl) and cl[j]+200000000<=cl[-1]:
        stop=np.searchsorted(cl,cl[j]+200000000,side="right")
        if stop==j+1:raise ValueError("no post-cut telemetry")
        np.testing.assert_array_equal(a[j],win.seq[len(rows),-1,4*n+start:4*n+start+n])
        rows.append(np.abs(a[j+1:stop]).max(0))
        j=np.searchsorted(cl,cl[j]+200000000)
    assert len(rows)==len(win.y)
    return np.stack(rows)


def split_features(w,mode):
    n=w.y.shape[2]
    a=w.seq if mode=="all" else w.seq[:,:,:4*n]
    return np.concatenate([a[:,-1],a.mean(1),np.abs(a).max(1),a[:,-1]-a[:,0]],1)


def fit(train,test,label,mode):
    x=np.concatenate([split_features(w,mode) for w in train])
    v=np.concatenate([split_features(w,mode) for w in test])
    mu=x.mean(0);sd=x.std(0).clip(1.e-6)
    x=((x-mu)/sd).clip(-8,8);v=((v-mu)/sd).clip(-8,8)
    y=np.concatenate([label[w.key] for w in train])
    center=y.mean(0)
    beta=np.linalg.solve(x.T@x+.015*len(x)*np.eye(x.shape[1]),x.T@(y-center))
    return np.maximum(0.,v@beta+center)


def assess(ds,split,train,test,label,task,idx):
    scale=1000. if task=="displacement" and ds!="ced" else 1.
    hist=np.concatenate([label[w.key] for w in train])
    thr=np.quantile(hist,.9,axis=0,method="higher")
    forecasts=[fit(train,test,label,k) for k in ("kinematic","all")]
    out=[]
    start=0
    for r in test:
        y=label[r.key]
        sl=slice(start,start+len(y));start+=len(y)
        ishigh=y>thr
        row=[]
        for forecast in forecasts:
            z=forecast[sl];err=z-y
            alert=z>thr
            row.append([np.abs(err).mean()*scale,np.sqrt((err**2).mean())*scale,err.mean()*scale,
                      int((alert&ishigh).sum()),int((alert&~ishigh).sum()),int(ishigh.sum()),ishigh.size])
        out.append((idx.index((ds,split,r.key)),row))
    return out


def run(a):
    idx,lookup,groups=inputs(a.source)
    meta=json.loads((RES/"p26_public_data.json").read_text())
    for k,v in meta["sources"].items():assert sha(a.source/k)==v
    report=[];errors=[]
    for name in p11.CORE:
        bank=[];motion={};drive={}
        for raw in p11.dataset(name,a):
            v=panel.make(raw)
            for k in ("sha256","input_sha256","prefix_sha256","target_sha256"):
                assert lookup[name,v.key][k]==v.audit[k]
            bank.append(v)
            motion[v.key]=np.sqrt((v.y**2).mean(1))
            if name in AUX:drive[v.key]=peak(raw,name,v)
        for split,train,test in panel.partitions(name,bank):
            assert not {v.audit["sha256"] for v in train}&{v.audit["sha256"] for v in test}
            assert {v.key for v in test}=={k[2] for k in idx if k[:2]==(name,split)}
            for task,labels in (("displacement",motion),(AUX.get(name,("",))[0],drive)):
                if not labels:continue
                for pos,line in assess(name,split,train,test,labels,task,idx):
                    report.append([pos,task]);errors.append(line)
            print(name,split,len(test),flush=True)
    f=a.u/"export/p31_public.npz"
    assert not f.exists()
    np.savez_compressed(f,errors=np.asarray(errors))
    store_json(f.with_suffix(".json"),dict(code=sha(Path(__file__)),sha=sha(f),index=report,
          fields=["mae","rmse","bias","tp","fp","events","axes_windows"],source=sha(RES/"p26_public_data.json")))
    print("PASS",len(report),"file and channel comparisons")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","source","u"):p.add_argument(k,type=Path)
    a=p.parse_args()
    a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    run(a)
