"""Check mixed-observation training against fixed P27 control paths and natural histories."""
import argparse,json
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha
from p27_cross_score import put


def score(write=False):
    f=RES/"p27_mixed.npz";orig=RES/"p27_natural.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    meta=json.loads(orig.with_suffix(".json").read_text())
    assert sha(f)==m["sha"] and m["original"]==sha(orig.with_suffix(".json")) and meta["sha"]==sha(orig)
    assert not m["hardware"] and len({r["sha"] for r in m["fits"]})==9
    assert {(r["mode"],r["seed"]) for r in m["fits"] if r["trace"][-1][0]==768}=={
        (k,s) for k in meta["classifiers"][:-1] for s in meta["seeds"]}
    for s in meta["seeds"]:
        n={v["coarse"] for v in m["fits"] if v["seed"]==s}
        assert len(n)==1 and 23500<next(iter(n))<25600
    for k,h in m["code"].items():assert sha(ROOT/"tools"/k)==h
    with np.load(f,allow_pickle=False) as z,np.load(orig,allow_pickle=False) as prior:
        for k in ("metrics","picks"):
            np.testing.assert_array_equal(z[k][:,:,[0,6]],prior[k][:,:,[0,6]])
        a=z["metrics"].astype(float);b=z["identity"].astype(float);p=z["picks"]
        prev=prior["metrics"].astype(float).mean(1)
        ids=prior["identity"].astype(float).mean(1)
    assert a.shape==(4,3,9,2048,4) and np.isfinite(a).all() and a.min()>=0
    assert b.shape==(4,3,4,2048,18) and np.isfinite(b).all() and b.min()>=-1.e-6
    assert np.isin(b[...,[5,6,7,8,9,10,11,12,13,16]],[0.,1.]).all()
    assert a[...,3].max()<.245 and p.shape==a.shape[:-1] and p.max()<7 and p.min()>=0
    rows=[];cls=[];pairs=[];seeds=[]
    for i,view in enumerate(meta["panels"]):
        x=a[i].mean(0);t=b[i].mean(0)
        for j,k in enumerate(meta["classifiers"]):
            cls.append(dict(panel=view,model=k,parents=256,**dict(zip(meta["fields"],t[j].mean(0)))))
            options=[(k+"_original",ids[i,j])]
            if j==2:options.extend([("plain",t[0]),("responses",t[1]),("shift",t[3])])
            for label,ref in options:
                for c in (0,1,2,3,4,9,10,16,17):
                    pairs.append(compare(view,k,label,meta["fields"][c],t[j,:,c].reshape(256,8),
                                          ref[:,c].reshape(256,8)))
        for j,k in enumerate(meta["methods"]):
            r=0 if j<6 else 6
            harm=(x[j,:,0]-x[r,:,0]).reshape(256,8).mean(1)
            rows.append(dict(panel=view,model=k,parents=256,**dict(zip(meta["metrics"],x[j].mean(0))),
                  angle95=np.quantile(x[j,:,1],.95),pick_change=(p[i,:,j]!=p[i,:,r]).mean(),
                  worse1=int((harm>1.).sum()),worst=harm.max()))
            for l,seed in enumerate(meta["seeds"]):
                seeds.append(dict(panel=view,model=k,seed=seed,**dict(zip(meta["metrics"],a[i,l,j].mean(0)))))
            if j==r:continue
            for label,ref in [(k+"_original",prev[i,j]),(meta["methods"][r],x[r])]:
                for c in (0,1,2):
                    pairs.append(compare(view,k,label,meta["metrics"][c],x[j,:,c].reshape(256,8),
                                         ref[:,c].reshape(256,8)))
    for k,vals in (("mixed_summary",rows),("mixed_identity",cls),("mixed_pairs",pairs),("mixed_seeds",seeds)):
        put(k,vals,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
