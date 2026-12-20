"""Check offline movement simulations with assumed slot alignment. CPU only."""
import json
import argparse
import numpy as np
from p21_score import compare,OUT,sha,check_code
from p22_score import table


def score(write):
    p=OUT/"p22_arrival.npz"
    meta=json.loads(p.with_suffix(".json").read_text())
    assert meta["sha"]==sha(p) and meta["original"]==sha(OUT/"p22_stats.npz")
    assert meta["steps"]==0 and meta["changed_parents"]==39 and meta["changed_slots"]==322
    for k,v in meta["code"].items():
        check_code(k,v)
    kinds=("grid","full","prior_only","gru")
    rows=[]
    with np.load(p,allow_pickle=False) as z,np.load(OUT/"p22_stats.npz",allow_pickle=False) as base:
        names=z["names"].tolist()
        assert names==meta["names"]==["grid"]+[k+"_"+str(i) for k in kinds[1:] for i in (5101,5102,5103)]
        np.testing.assert_array_equal(z["hz50"],base["hz50"][[base["names"].tolist().index(k)
                                            for k in names]][:,:,[3,4]])
        for panel in ("jitter","late","known"):
            a=z[panel].astype(float)
            assert a.shape==(10,2048,2) and np.isfinite(a).all() and a.min()>=0
            for i,k in enumerate(kinds):
                sl=slice(0,1) if i==0 else slice(1+(i-1)*3,1+i*3)
                for j,col in enumerate(("dq_mrad","regret_mrad")):
                    x,y=(v[sl,:,j].astype(float).mean(0).reshape(256,8) for v in (a,z["hz50"]))
                    d=compare(panel,k,k+"_ideal50",col,x,y)
                    rows.append(dict(mean=x.mean(),baseline=y.mean(),**d))
    table("arrival",rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
