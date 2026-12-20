"""Audit causal fixed-posterior comparisons and separate truth-only scalar diagnostics."""
import argparse,json
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha
from p27_cross_score import put


def score(write=False):
    f=RES/"p27_direction.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert sha(f)==m["sha"] and m["code"]==sha(ROOT/"tools/p27_direction.py")
    assert m["roots"]==dict(new=27122101,follow=27122103) and m["seeds"]==[5101,5102,5103]
    assert m["panels"]==["new_dense","new_coarse","follow_dense","follow_coarse"]
    assert not m["hardware"] and m["metrics"]==["dq","angle","regret"]
    assert m["oracle"]==["scale","zero","full","delta_rms","best_scalar","best_contrasts"]
    methods=m["names"]
    assert methods==["vote"]+[k+"_"+g for k in ("joint","locked") for g in ("full","half","gate","roll")]
    with np.load(f,allow_pickle=False) as z:
        a=z["metrics"].astype(float);b=z["projections"].astype(float);p=z["picks"]
    assert a.shape==(4,3,9,2048,3) and np.isfinite(a).all() and a.min()>=0
    assert p.shape==a.shape[:-1] and p.max()<7 and p.min()>=0
    assert b.shape==(4,3,2,2048,6) and np.isfinite(b).all() and b.min()>=0
    assert b[...,:3].max()<=1. and np.isin(b[...,1:3],[0,1]).all()
    for i,k in enumerate(("results","follow")):
        path=RES/f"p27_{k}.json"
        assert sha(path)==m["sources"][k]
        keys=json.loads(path.read_text())["methods"]
        s=slice(2*i,2*i+2)
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as original:
            for u,v in ([(0,"vote"),(1,"vote_path")] if not i else [(0,"vote"),(7,"transfer")]):
                j=keys.index(v)
                np.testing.assert_array_equal(p[s,:,u],original["picks"][:,:,j])
                prev=original["metrics"][:,:,j][:,:,:,[0,4]] if i else original["individual"][:,:,j]
                np.testing.assert_allclose(a[s,:,u][:,:,:,[0,2]],prev,atol=3.e-5,rtol=3.e-6)
    summaries=[];pairs=[];limits=[]
    for i,panel in enumerate(m["panels"]):
        v=a[i].mean(0)
        for j,name in enumerate(methods):
            summaries.append(dict(panel=panel,model=name,parents=256,**dict(zip(m["metrics"],v[j].mean(0))),
                angle95=np.quantile(v[j,:,1],.95),pick_change=(p[i,:,j]!=p[i,:,0]).mean(),
                worse1=int(((v[j,:,0]-v[0,:,0]).reshape(256,8).mean(1)>1.).sum())))
            refs=[0] if j else []
            if j in (3,7):refs += [j-1,j+1]
            if j==7:refs.append(3)
            for idx in refs:
                for c,field in enumerate(m["metrics"]):
                    pairs.append(compare(panel,name,methods[idx],field,
                        v[j,:,c].reshape(256,8),v[idx,:,c].reshape(256,8)))
        for j,k in enumerate(("joint","locked")):
            o=b[i,:,j]
            assert (o[...,5]<=o[...,4]+1.e-6).all()
            assert (o[...,4]<=np.take(a[i,...,0],[0,1+4*j,2+4*j],axis=1).min(axis=1)+1.e-6).all()
            limits.append(dict(panel=panel,source=k,parents=256,**dict(zip(m["oracle"],o.mean((0,1)))),
                vote=v[0,:,0].mean(),max_scalar_pct=100.*(1.-o[...,4].mean()/v[0,:,0].mean()),
                max_split_pct=100.*(1.-o[...,5].mean()/v[0,:,0].mean())))
    for k,r in (("direction_summary",summaries),("direction_pairs",pairs),("direction_oracle",limits)):
        put(k,r,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
