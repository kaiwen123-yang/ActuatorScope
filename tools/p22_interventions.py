"""CPU check of post-hoc frozen interventions. Uses the P22 published score archives."""
import argparse
import json
import numpy as np
from p21_score import check_code,OUT,sha,compare
from p22_score import table,SEEDS


def main(write):
    file=OUT/"p22_probe.npz"
    meta=json.loads(file.with_suffix(".json").read_text())
    assert meta["sha"]==sha(file) and meta["source"]==sha(OUT/"p22_stats.json")
    check_code("p22_probe.py",meta["code"])
    rows=[]
    with np.load(file,allow_pickle=False) as z,np.load(OUT/"p22_stats.npz",allow_pickle=False) as old:
        modes=z["modes"].tolist()
        assert modes==meta["modes"]==["grid","full","frozen_no_filter","frozen_filter_only",
                                      "prior_only","prior_only_no_filter"]
        for panel in ("rotor","slow","hz50","mixed"):
            a=z[panel].astype(float)
            n=8192 if panel=="mixed" else 2048
            assert a.shape==(3,len(modes),n,2) and np.isfinite(a).all() and a.min()>=0
            target=old[panel]
            for k in ("grid","full","prior_only"):
                for i,seed in enumerate(SEEDS):
                    pos=old["names"].tolist().index(k if k=="grid" else f"{k}_{seed}")
                    np.testing.assert_array_equal(a[i,modes.index(k)],target[pos][:,[3,4]])
            vals=dict(zip(modes,a.mean(0)))
            for m,v in vals.items():
                refs={"full":["grid","frozen_no_filter"],"prior_only":["grid","prior_only_no_filter"]}
                for other in refs.get(m,["grid"]):
                    if m==other:
                        continue
                    for j,key in enumerate(("dq_mrad","regret_mrad")):
                        x,y=(b[:,j].reshape(256,-1) for b in (v,vals[other]))
                        d=compare(panel,m,other,key,x,y)
                        rows.append(dict(mean=x.mean(),ref_mean=y.mean(),
                                         worse_gt1=int(((x-y).mean(1)>1).sum()),**d))
    table("interventions",rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    main(p.parse_args().write)
