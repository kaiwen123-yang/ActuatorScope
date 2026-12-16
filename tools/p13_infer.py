"""Compare trained GN4 readouts using the same information, references and menus."""
import csv
import json
import os
from pathlib import Path
import numpy as np
import torch
from p13_train import KINDS, SEEDS, RUN, ROOT, WORK, encode_inputs, predict, read
from p13_net_io import restore
# The legacy CPU generator hides CUDA on import. This reader opens only verified
# blocks. Preserve the caller's CUDA visibility, including an explicit mask.
cuda_mask = os.getenv("CUDA_VISIBLE_DEVICES")
from p13_transfer import read_fresh
if cuda_mask is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES",None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_mask
from p11_dag import record,locked,now
from p11_family import digest

OUT = ROOT/"results"
LABELS = ["gn","signed"]+[f"{k}_{s}" for k in KINDS for s in SEEDS]


def summarize(x,cost,y,w,ref,true):
    # Mean per-plan trajectory RMS, effect wrt first branch, and score error after centering.
    err = y-true
    effect = err[:,1:]-err[:,:1]
    j = ((true-ref[:,None]).square().mean(-1)).sqrt()
    gap = cost-j
    stats = (err.square().mean(-1).sqrt().mean(-1),
             effect.square().mean(-1).sqrt().mean(-1),
             ((gap-gap.mean(-1,keepdim=True)).square().mean(-1)).sqrt(),
             .5*(w-x[3]).abs().sum(-1))
    return cost.argmin(-1),torch.stack(stats,-1)


@torch.inference_mode()
def compare(panel,models):
    outputs = {}
    check = {k:[] for k in models}
    for n,chunk in enumerate(read("validation") if panel=="V" else read_fresh()):
        if n%8==0:
            record(WORK/"inference/heartbeat.json",dict(panel=panel,segment=n*64,updated=now()))
        f = {k:torch.as_tensor(v,device="cuda") for k,v in chunk.items()}
        x = encode_inputs(f)
        ref,true = f["ref"],f["truth"]
        actual = ((true.double()-ref[:,None].double()).square().mean(-1)).sqrt()
        baseline = []
        votes = []
        for q in (f["base"],f["base"]+f["signed"].repeat_interleave(10,-1)):
            bill = ((q.double()-ref[:,None,None].double()).square().mean(-1)).sqrt()
            j = (bill*f["weight"][:,:,None]).sum(1)
            mean = (q*f["weight"][:,:,None,None]).sum(1)
            baseline.append(summarize(x,j,mean,f["weight"],ref,true))
            votes.append(bill.argmin(-1))
        for key,net in models.items():
            j,y,w = predict(net,(*x,ref))
            assert torch.isfinite(j).all() and torch.isfinite(w).all()
            baseline.append(summarize(x,j,y,w,ref,true))
            if panel=="V":
                check[key].append((j.cpu(),y.cpu(),w.cpu()))
        decisions,metrics = [torch.stack(items,1) for items in zip(*baseline)]
        data = dict(actual=actual,pick=decisions.byte(),votes=torch.stack(votes,1).byte(),metrics=metrics.float())
        for name,z in data.items():
            outputs.setdefault(panel+"_"+name,[]).append(z.cpu().numpy())
    if panel=="V":
        for key,blocks in check.items():
            with np.load(RUN/key/"valid.npz",allow_pickle=False) as trained:
                for name,parts in zip(("cost","mean","weights"),zip(*blocks)):
                    np.testing.assert_allclose(torch.cat(parts).numpy(),trained[name],atol=1.e-5,rtol=1.e-5)
    print(panel,len(outputs[panel+"_pick"])*64,"histories checked",flush=True)
    return {k:np.concatenate(v) for k,v in outputs.items()}


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    nets = {}
    receipt = {}
    rows = []
    for k in KINDS:
        for s in SEEDS:
            key = f"{k}_{s}"
            nets[key],m,curve = restore(k,s,"cuda")
            receipt[key] = {i:m[i] for i in ("config","parameters","hashes")}
            rows.extend(dict(kind=k,seed=s,**line) for line in curve)
    assert LABELS[2:]==list(nets) and len(rows)==10*len(nets)
    out = {}
    for panel in ("V","H"):
        out.update(compare(panel,nets))
    assert all(np.isfinite(x).all() for x in out.values())
    path = OUT/"p13_net_stats.npz"
    np.savez_compressed(path,**out,labels=LABELS)
    curves = OUT/"p13_net_curves.csv"
    with curves.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rec=dict(seeds=SEEDS,train_parents=512,validation_parents=128,fresh_parents=512,
             models=receipt,stats=digest(path),curves=digest(curves),hardware=False,
             metrics=["position_mrad","effect_mrad","centered_cost_mrad","weight_tv"])
    record(OUT/"p13_net_receipt.json",rec)
    record(WORK/"inference/final.done",dict(exit=0,products=[rec["stats"],rec["curves"]]))


if __name__=="__main__":
    with locked(WORK/"inference"):
        main()
