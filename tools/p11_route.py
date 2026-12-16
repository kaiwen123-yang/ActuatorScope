"""Paired inference-time perturbations of fixed ForkFormer checkpoints. Validation only."""
import json
import numpy as np
import torch

from p11_decide import IDX, interval, group, differences, hash_arrays
from p11_family import WORK, digest
from p11_train import RUN, SEEDS, predict, ForkFormer
from fork.data import tensors
from p11_tasks import table


def run():
    torch.set_num_threads(5)
    d = tensors("validation","cpu")
    modes = ["trained","bias_zero","axis_roll","without_innovation","without_id","last","equal_scores"]
    frozen, receipts = {}, []
    for seed in SEEDS:
        src = RUN/f"fork_{seed}_20000"
        info = json.loads((src/"train.done").read_text())
        assert info["step"]==info["updates"]==20000 and info["exit_code"]==0
        full = []
        for mode in modes:
            path = src/("last.pt" if mode=="last" else "best.pt")
            assert info["outputs"][path.name]==digest(path)
            saved = torch.load(path,map_location="cpu",weights_only=True)
            model = ForkFormer()
            model.load_state_dict(saved["model"])
            if mode=="bias_zero":
                model.beta = 0.
            elif mode=="axis_roll":
                model.variant = "shuffle"
            elif mode=="without_innovation":
                model.innovation = False
            elif mode=="without_id":
                model.id_tokens = False
            elif mode=="equal_scores":
                # Set the learned logits and the input score to constants.
                model.weight = torch.nn.Linear(model.width,1,bias=False)
                torch.nn.init.zeros_(model.weight.weight)
            inputs = d if mode!="equal_scores" else (*d[:3],torch.zeros_like(d[3]),*d[4:])
            y,_,_,w = predict(model,inputs)
            assert np.isfinite(y).all()
            if mode=="trained":
                with np.load(src/"validation.npz") as f:
                    np.testing.assert_allclose(y,f["y"],atol=.08,rtol=1e-5)
            full.append(y.astype(float))
            receipts.append(dict(seed=seed,mode=mode,step=saved["step"],source_sha=digest(path),
                           output_sha=hash_arrays(y),effective=(1/(w*w).sum(1)).mean()))
        frozen[seed] = full
        print("frozen",seed,flush=True)
    # Never route by true events. These labels enter only after forecasting.
    with np.load(WORK/"validation.npz") as data:
        j,ref = 1000*data["labels"],1000*data["ref"]
        clipped = data["clip"]
        trusted = data["rx"][:,-1,7].astype(bool)
    masks = dict(all=IDX>=0,never=~clipped.any(1),recovered=clipped.any(1)&~clipped[:,-1],
                 active=clipped[:,-1],source_clock=trusted,receive_only=~trusted)
    assert sum(masks[k].sum() for k in ("never","recovered","active"))==len(IDX)
    rows = []
    for seed in SEEDS:
        base = differences(frozen[seed][0],j,ref)
        for name,values in zip(modes,frozen[seed]):
            errors = differences(values,j,ref)
            for sub,keep in masks.items():
                count = keep.reshape(128,8).sum(1)
                select = count>0
                # Only parents with that diagnostic condition contribute, equally.
                def mean(x):
                    return ((x*keep).reshape(128,8).sum(1)[select]/count[select])
                for metric in ("position","effect","regret"):
                    e = mean(errors[metric])
                    b = mean(base[metric])
                    rows.append(dict(seed=seed,mode=name,subgroup=sub,metric=metric,
                                     parents=len(e),histories=keep.sum(),mean_mrad=e.mean(),
                                     trained_mrad=b.mean(),change=(e-b).mean(),paired=e-b))
    final = []
    for i in range(len(rows)//3):
        sample = rows[i::len(rows)//3]
        assert len(sample)==3 and len({(x["mode"],x["subgroup"],x["metric"]) for x in sample})==1
        diff = np.mean([x["paired"] for x in sample],axis=0)
        n = len(diff)
        draws = np.random.default_rng(111217).integers(0,n,size=(10000,n))
        low,high = np.quantile(diff[draws].mean(1),[.025,.975])
        row = {k:v for k,v in sample[0].items() if k not in ("seed","paired")}
        for metric in ("mean_mrad","trained_mrad","change"):
            row[metric] = np.mean([x[metric] for x in sample])
        final.append(dict(row,lo=low,hi=high,
                     **{f"change_{x['seed']}":x["change"] for x in sample}))
    table("route",final)
    table("route_lock",receipts)
    print("verified",len(final),len(receipts))


if __name__=="__main__":
    run()
