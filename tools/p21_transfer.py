"""Exclude one MATLAB model tier from ALL updates; evaluate only that tier."""
from pathlib import Path
import argparse
import hashlib
import json
from unittest.mock import patch
import numpy as np
import torch
import p21_train as t
from p21_eval import measures
from p21_pack import LEVELS
from p21_data import FEATURES,read
from p19_bench import digest,store_json,require

KINDS=("guided","matched","plain","gru")
BUDGET=1536


def order(seed,level):
    rng=np.random.default_rng(seed)
    allowed=np.array([i for i in range(32) if i%4!=level])
    rows=[]
    for epoch in range(8):
        perm=allowed[rng.random((1024,24)).argsort(1)]
        for col in range(24):
            p=rng.permutation(1024)
            rows.append(p*32+perm[p,col])
    ids=np.ascontiguousarray(rows,np.int64).reshape(BUDGET,128)
    counts=np.bincount(ids.ravel(),minlength=32768)
    assert np.array_equal(counts,np.where(np.arange(32768)%4==level,0,8))
    assert np.all(np.diff(np.sort(ids//32,axis=1),axis=1)>0)
    return ids


def config(root,level):
    # Only the optimizer step count, sampler and run directory change.
    cfg=t.settings(root)
    cfg.update(steps=BUDGET,base=[],small=list(KINDS),held=LEVELS[level],
               transfer=digest(Path(__file__)))
    return cfg


def fit(root,worker):
    data=t.train_arrays(root)
    for level,name in enumerate(LEVELS):
        cfg=config(root,level)
        def schedule(seed):
            return order(seed,level)
        with patch.object(t,"STEPS",BUDGET),patch.object(t,"ordering",schedule), \
                patch.object(t,"settings",lambda folder:cfg):
            for kind in KINDS:
                t.train(root/"hold"/name,data,("small",kind,t.SEEDS[worker]))


@torch.inference_mode()
def evaluate(root,out):
    scores=[]
    picks=[]
    names=[]
    meta=[]
    for level,level_name in enumerate(LEVELS):
        inputs=read(root,"dev",[*FEATURES,"y","theta","score","ref"])
        data={k:torch.tensor(np.asarray(a[level::4]),device="cuda",dtype=(
            torch.float64 if k in ("score","ref") else torch.float32)) for k,a in inputs.items()}
        require(len(data["y"])==2048,"held tier length")
        cfg=config(root,level)
        level_predictions=[]
        level_picks=[]
        for kind in KINDS:
            for seed in t.SEEDS:
                name=f"small_{kind}_{seed}"
                folder=root/"hold"/level_name/"run"/name
                row=json.loads((folder/"done.json").read_text())
                require(row["steps"]==BUDGET and row["history"][-1][0]==BUDGET and
                        row["sha"]==digest(folder/"final.pt"),"weight verification")
                require(row["cfg"]==dict(name=name,settings=cfg,
                        order=hashlib.sha256(order(seed,level).tobytes()).hexdigest()),"held split")
                meta.append(dict(held=level_name,name=name,sha=row["sha"],order=row["cfg"]["order"],
                                 steps=BUDGET,params=row["params"],seconds=row["seconds"]))
                model=t.Actuator(kind,"small")
                model.load_state_dict(torch.load(folder/"final.pt",map_location="cpu",weights_only=True))
                model.cuda().eval()
                measures_by_batch=[]
                choices=[]
                for i in range(0,2048,128):
                    x={k:data[k][i:i+128] for k in FEATURES}
                    a=model(x)
                    pred=a["y"].double()
                    price=((pred[...,0]-data["ref"][i:i+128,None]).square().mean(-1)).sqrt()
                    action=price.argmin(-1)
                    choices.append(action)
                    y={k:data[k][i:i+128] for k in ("y","score","theta")}
                    measures_by_batch.append(measures(pred,action,a["theta"],y))
                err=torch.cat(measures_by_batch).cpu().numpy()
                require(np.isfinite(err).all(),"invalid score")
                err[:,[0,3]]*=1000.
                level_predictions.append(err.astype(np.float32))
                level_picks.append(torch.cat(choices).cpu().numpy().astype(np.uint8))
                if not level:
                    names.append(name)
        scores.append(np.stack(level_predictions))
        picks.append(np.stack(level_picks))
        print("held",level_name,"PASS",len(level_picks),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    dest=out/"p21_hold.npz"
    require(not dest.with_suffix(".json").exists(),"existing transfer scores")
    np.savez_compressed(dest,names=np.array(names),values=np.stack(scores,axis=2).reshape(12,8192,-1),
                        pick=np.stack(picks,axis=2).reshape(12,8192))
    store_json(dest.with_suffix(".json"),dict(weights=meta,sha=digest(dest),code=digest(Path(__file__)),
        data=digest(root/"data.json"),levels=list(LEVELS),train=19122001,dev=19122002))
    print("PASS held-out tiers",len(meta))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--worker",type=int,choices=[0,1,2])
    cli.add_argument("--eval",type=Path)
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.09)
    if args.eval:
        evaluate(args.root,args.eval)
    else:
        require(args.worker is not None,"training worker")
        fit(args.root,args.worker)
