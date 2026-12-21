"""Paired post-primary replication, preserving the original plan and weights."""
import argparse
import numpy as np
from p31_fork_score import receipt,sha,ROOT
from p31_score import SEEDS,paired,FIELDS
from p31_tables import put

NAMES=["base","risk","blind","fixed","risk_q20","blind_q20"]


def score(write=False):
    m,z=receipt("confirm")
    original,_=receipt("control")
    assert m["seed"]==31122103 and m["seeds"]==SEEDS and m["models"]==NAMES
    assert m["plan"]==sha(ROOT/"experiments/phase1/p31_confirm_plan.md")
    assert m["fitted"]==original["fitted"] and len(set(m["source"]))==8
    assert not set(m["source"]).intersection(original["inputs"])
    x=z["metrics"].astype(float)
    a=z["choices"]
    assert x.shape==(2,3,6,2048,9) and a.shape==(2,3,6,2048,12)
    assert np.isfinite(x).all() and x.min()>=0 and x[...,4].max()<=1
    assert a.min()>=0 and a.max()<7
    np.testing.assert_array_equal(a[0,...,:5],a[1,...,:5])
    np.testing.assert_allclose(x[...,0],x[...,1]+2*x[...,2]+2*x[...,3]+10*x[...,4],rtol=3e-6,atol=1e-5)
    np.testing.assert_array_equal(x[...,7],(a[...,1:]!=a[...,:-1]).sum(-1))
    np.testing.assert_array_equal(x[...,8],(a!=0).sum(-1))
    assert x[:,:,0,:,6].max()==0 and x[...,6].max()<=9
    rows=[];pairs=[];seeds=[];trade=[]
    for i,key in enumerate(("heavy","pulse")):
        v=x[i,...,:6].mean(0)
        for j,name in enumerate(NAMES):
            parent=v[j].reshape(256,8,6).mean(1)
            rows.append(dict(load=key,model=name,parents=256,**dict(zip(FIELDS,parent.mean(0))),
                tail13=np.sort(parent[:,0])[-13:].mean(),worst=parent[:,0].max(),
                peak95=np.quantile(v[j,:,2],.95),max_iq=x[i,:,j,:,2].max(),
                overrides=int(x[i,:,j,:,6].sum()),eligible=3*2048*9,rate=x[i,:,j,:,6].mean()/9))
            for sid,seed in enumerate(SEEDS):
                vals=x[i,sid,j].mean(0)
                seeds.append(dict(load=key,model=name,seed=seed,**dict(zip(FIELDS,vals[:6])),
                                  gap=vals[0]-x[i,sid,0,:,0].mean(),rate=vals[6]/9))
        for j,k in [(j,0) for j in range(1,6)]+[(2,1),(5,4),(2,5),(1,4),(2,3)]:
            for col,label in enumerate(FIELDS):
                pairs.append(paired(key,NAMES[j],NAMES[k],label,v[j,:,col],v[k,:,col]))
            d=(v[j]-v[k]).reshape(256,8,6).mean(1)
            trade.append(dict(load=key,model=NAMES[j],reference=NAMES[k],parents=256,
                   help1=int((d[:,0]<-1.).sum()),harm1=int((d[:,0]>1.).sum()),
                   worst_increase=d[:,0].max(),worst_parent=int(d[:,0].argmax()),
                   peak_increase=d[:,2].max(),shaft_increase=d[:,3].max(),
                   better_all=int((d[:,1:4]<0).all(1).sum()),worse_all=int((d[:,1:4]>0).all(1).sum())))
    for k,v in (("confirm_summary",rows),("confirm_pairs",pairs),("confirm_seeds",seeds),
                ("confirm_trade",trade)):put(k,v,write)
    primary=[r for r in pairs if r["model"]=="blind" and r["reference"]=="base" and r["metric"]=="total"]
    assert len(primary)==2
    print("Replication mean criterion",all(r["difference"]<0 and r["hi"]<0 for r in primary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
