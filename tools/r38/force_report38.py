"""Verify fitted OMX models and aggregate by whole recording, not by windows."""
from collections import defaultdict
import csv
import hashlib
import numpy as np

from core38 import read,write,sha,SEEDS
from force38 import WORK, STORE, MODES, FOLDS, STEPS, block, export_csv


def verify():
    source = read(WORK/"data.json")
    signatures = []
    mapping = {}
    for fold in FOLDS:
        for method in MODES:
            for seed in SEEDS:
                p = WORK/f"net_{fold}_{method}_{seed}"
                info = read(p.with_suffix(".json"))
                assert sha(p.with_suffix(".pt"))==info["weights"]
                assert sha(p.with_suffix(".npz"))==info["prediction"]
                assert info["version"]["data"]==sha(WORK/"data.json")
                assert info["version"]["code"]==source["source"]
                assert np.isfinite(info["training"]).all() and len(info["training"])==24
                signatures.append(dict(fold=fold,model=method,seed=seed,weights=info["weights"],
                                       prediction=info["prediction"],parameters=info["params"],
                                       epochs=len(info["training"]),final_train=info["training"][-1]))
        train = block(fold,"train")
        valid = block(fold,"validation")
        # Count identical command windows and observed inputs; an identical action alone
        # can be deliberate. Never treat the repetitions as distinct platforms.
        def keys(x,k):
            return [hashlib.sha256(v[:,:k].tobytes()).digest() for v in x["x"]]
        for k in [8,32]:
            base = set(keys(train,k))
            hits = np.array([key in base for key in keys(valid,k)])
            mapping[fold+("_cmd" if k==8 else "_packet")] = dict(n=len(hits),identical=int(hits.sum()))
    export_csv("omx_models.csv",signatures)
    return mapping


def summarize():
    rows = list(csv.DictReader((STORE/"omx.csv").open()))
    assert len(rows)==1800
    seen = defaultdict(list)
    for v in rows:
        g = "same" if v["fold"]=="seen" else "new"
        if g=="new":
            assert v["fold"]==v["direction"][6]
        seen[g,v["method"],v["timing"],int(v["step"])].append(v)
    out = []
    for (fold,m,timing,step),vals in seen.items():
        dist = defaultdict(list)
        for v in vals:
            dist[(v["direction"],int(v["reference"]))].append(v)
        assert len(dist)==12 and all(len(q)==(3 if m in MODES else 1) for q in dist.values())
        def vector(col,flag=0):
            return {name:float(np.mean([float(y[col])for y in v]))for (name,r),v in dist.items()if r==flag}
        rmse = vector("rmse_vector_N")
        worst = max(rmse,key=rmse.get)
        out.append(dict(scope=fold,model=m,history=timing,horizon=step,
                        n_force=6,n_ref=6,vector_rmse_N=np.mean(list(rmse.values())),
                        worst=worst,worst_N=rmse[worst],active_rmse_N=np.mean(list(vector("active_rmse_N").values())),
                        axis_mae_N=np.mean(list(vector("mae_axis_N").values())),
                        ref_mean_N=np.mean(list(vector("magnitude_N",1).values())),
                        ref_above1_rate=np.mean(list(vector("rate_1N",1).values()))))
    export_csv("omx_summary.csv",out)


if __name__=="__main__":
    overlap = verify()
    summarize()
    print(overlap)
    write(STORE/"omx_integrity.json",dict(overlap=overlap,models=36,
          files={k:sha(STORE/k)for k in ("omx.csv","omx_summary.csv","omx_models.csv")}))
