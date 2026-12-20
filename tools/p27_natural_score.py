"""Reproduce 108-way identification and its paired effect on the original action forecast."""
import argparse,json
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha
from p27_cross_score import put


def score(write=False):
    f=RES/"p27_natural.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert sha(f)==m["sha"] and m["train"]==19122001 and not m["hardware"]
    assert m["roots"]=={"new":27122101,"follow":27122103}
    assert m["panels"]==["new_dense","new_coarse","follow_dense","follow_coarse"]
    assert m["seeds"]==[5101,5102,5103] and m["classifiers"]==["plain","responses","events","shift"]
    for k,h in m["sources"].items():assert sha(RES/f"p27_{k}.json")==h
    for k,h in m["code"].items():assert sha(ROOT/"tools"/k)==h
    assert len({r["sha"] for r in m["fits"]})==9
    assert {(r["mode"],r["seed"]) for r in m["fits"] if r["trace"][-1][0]==768}=={
        (k,s) for k in m["classifiers"][:-1] for s in m["seeds"]}
    names=m["methods"]
    assert names==["vote","vote_plain","vote_responses","vote_events","vote_delay","vote_shift",
                   "joint","joint_events","joint_delay"]
    assert m["metrics"]==["dq","angle","regret","tv"] and len(m["fields"])==18
    with np.load(f,allow_pickle=False) as z:
        a=z["metrics"].astype(float);b=z["identity"].astype(float);p=z["picks"]
    assert a.shape==(4,3,9,2048,4) and np.isfinite(a).all() and a.min()>=0
    assert b.shape==(4,3,4,2048,18) and np.isfinite(b).all() and b.min()>=-1.e-6
    assert np.isin(b[...,[5,6,7,8,9,10,11,12,13,16]],[0.,1.]).all()
    assert p.shape==a.shape[:-1] and p.min()>=0 and p.max()<7
    assert a[...,3].max()<.245 and a[:,:,[0,6],:,3].max()==0
    for i,k in enumerate(("results","follow")):
        path=RES/f"p27_{k}.json"
        keys=json.loads(path.read_text())["methods"]
        s=slice(2*i,2*i+2)
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as orig:
            for j in (0,6):
                v=keys.index(names[j])
                np.testing.assert_array_equal(p[s,:,j],orig["picks"][:,:,v])
                old=orig["metrics"][:,:,v][:,:,:,[0,4]] if i else orig["individual"][:,:,v]
                np.testing.assert_allclose(a[s,:,j][:,:,:,[0,2]],old,atol=3.e-5,rtol=3.e-6)
    summary=[];ids=[];pairs=[];seeds=[]
    for i,view in enumerate(m["panels"]):
        x=a[i].mean(0);t=b[i].mean(0)
        for j,k in enumerate(m["classifiers"]):
            ids.append(dict(panel=view,model=k,parents=256,**dict(zip(m["fields"],t[j].mean(0)))))
            if j!=2:
                for c in (0,1,2,3,4,9,10,11,16,17):
                    pairs.append(compare(view,"events",k,m["fields"][c],
                                         t[2,:,c].reshape(256,8),t[j,:,c].reshape(256,8)))
        for j,k in enumerate(names):
            ref=0 if j<6 else 6
            harm=(x[j,:,0]-x[ref,:,0]).reshape(256,8).mean(1)
            summary.append(dict(panel=view,model=k,parents=256,**dict(zip(m["metrics"],x[j].mean(0))),
                  angle95=np.quantile(x[j,:,1],.95),pick_change=(p[i,:,j]!=p[i,:,ref]).mean(),
                  worse1=int((harm>1.).sum()),worst=harm.max()))
            for l,seed in enumerate(m["seeds"]):
                seeds.append(dict(panel=view,model=k,seed=seed,**dict(zip(m["metrics"],a[i,l,j].mean(0)))))
            for u in ([ref] if j!=ref else [])+([1,2,4,5] if j==3 else []):
                for c in (0,1,2):
                    pairs.append(compare(view,k,names[u],m["metrics"][c],
                                         x[j,:,c].reshape(256,8),x[u,:,c].reshape(256,8)))
    for k,rows in (("natural_summary",summary),("natural_identity",ids),("natural_pairs",pairs),
                   ("natural_seeds",seeds)):
        put(k,rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
