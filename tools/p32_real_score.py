"""Public per-file and per-record summaries; no pooling heterogeneous physical units."""
import argparse,json
from pathlib import Path
import numpy as np
from p26_public_score import inputs
from p32_tables import read,receipt,put,sha,RES


def ratio(a,b):return a/b if b else ""


def score(source=RES,write=False):
    ref=RES/"p31_public.npz"
    m,z=receipt("public")
    old=json.loads(ref.with_suffix(".json").read_text())
    assert old["index"]==m["index"] and old["sha"]==sha(ref)==m["source"]
    assert all(sha(source/k)==v for k,v in json.loads((RES/"p26_public_data.json").read_text())["sources"].items())
    idx,_,_=inputs(source)
    keys=[(*idx[j][:2],task) for j,task in m["index"]]
    y=z["errors"]
    assert y.shape==(839,6,5) and np.isfinite(y).all() and y.min()>=0
    assert (y[:,:,3:]==y[:,0:1,3:]).all() and (y[:,:,1]<=y[:,:,3]).all() and (y[:,:,2]<=y[:,:,4]-y[:,:,3]).all()
    with np.load(ref,allow_pickle=False) as f:
        np.testing.assert_allclose(y[:,:2],f["errors"][:,:,[0,3,4,5,6]],atol=1e-8)
    assert m["names"]==["motion","fresh","lag20","lag40","refit20","refit40"]
    pub=[];pairs=[]
    for group in sorted(set(keys)):
        ds,split,task=group
        d=y[[i for i,k in enumerate(keys) if k==group]]
        cols=dict(dataset=ds,split=split,task=task,files=len(d))
        for i,k in enumerate(m["names"]):
            w=d[:,i];_,tp,fp,events,n=w.sum(0)
            pub.append(dict(**cols,mode=k,mae=w[:,0].mean(),events=int(events),n=int(n),tp=int(tp),fp=int(fp),
                        recall=ratio(tp,events),fpr=ratio(fp,n-events)))
        for i,j in ((1,0),(2,1),(3,1),(4,2),(5,3),(5,1),(5,0)):
            gap=d[:,i,0]-d[:,j,0]
            pairs.append(dict(**cols,model=m["names"][i],reference=m["names"][j],delta=gap.mean(),
                 percent=100*gap.mean()/max(d[:,j,0].mean(),1e-12),
                 improved=int((gap< -1e-10).sum()),worse=int((gap>1e-10).sum())))
    assert len(pub)==258
    put("panel",pub,write);put("panel_pairs",pairs,write)
    a=read("ak");assert a["source"]==sha(RES/"p29_ak.json") and a["offline"]
    assert len(a["rows"])==90
    out=[]
    for k in ("chirp","multisine"):
        for mode in m["names"][1:]:
            for rule in ("raw","budget","upper"):
                rows=[r for r in a["rows"] if (r["signal"],r["condition"],r["rule"])==(k,mode,rule)]
                assert sorted(r["held"] for r in rows)==[1,2,3]
                n,pos,tp,fp,cp,cn=[sum(r[j] for r in rows) for j in ("n","high","tp","fp","cal_fp","cal_neg")]
                if rule=="budget":assert cp/cn<=.05
                out.append(dict(signal=k,condition=mode,rule=rule,records=len(rows),n=n,high=pos,miss=pos-tp,
                        tp=tp,fp=fp,fpr=fp/(n-pos),recall=tp/pos,cal_fpr=cp/cn,
                        mae_A=np.mean([r["mae"] for r in rows])))
    put("motor",out,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=RES);p.add_argument("--write",action="store_true")
    a=p.parse_args();score(a.source,a.write)
