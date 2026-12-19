"""Preserve 1,024-step models, continue the exact optimizer and common batches."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import torch
import numpy as np
import p15_train as t
from p15_train import SEEDS,BASE,MODELS,WORK,fam,record,locked

EXTRA=WORK/"extended"
SCALES=("1440k","14400k")
N=2048
original=t.schedule


def longer(seed,steps=N):
    assert steps==N
    return tuple(np.concatenate((a,b),axis=0) for a,b in zip(original(seed),original(seed+100000)))


def resume(data,size,kind,seed):
    name=f"{size}_{kind}_{seed}"
    base=MODELS/name
    folder=EXTRA/name
    prior=t.config(size,kind,seed)
    first=json.loads((base/"train.done").read_text())
    assert first["config"]==prior and first["exit"]==0
    assert fam.digest(base/"last.pt")==first["checkpoint"]
    lineage=hashlib.sha256((prior["source"]+fam.digest(Path(__file__))+first["checkpoint"]).encode()).hexdigest()
    with locked(folder),patch.multiple(t,MODELS=EXTRA,STEPS=N,schedule=longer,signature=lambda:lineage):
        if not (folder/"last.pt").exists():
            values=torch.load(base/"last.pt",map_location="cpu",weights_only=True)
            assert values["config"]==prior and values["step"]==1024
            values["config"]=t.config(size,kind,seed)
            t.save(folder/"last.pt",values)
            record(folder/"origin.json",dict(sha=first["checkpoint"],prior=prior,step=1024))
            del values
        out=t.train_one(data,size,kind,seed)
        assert out["trace"][:8]==first["trace"] and out["trace"][-1]["step"]==N


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    data=t.matrices("train")
    pending=[(size,k,s) for s in SEEDS for size in SCALES for k in BASE]
    import time
    while pending:
        ready=[v for v in pending if (MODELS/"{}_{}_{}".format(*v)/"train.done").exists()]
        if not ready:
            record(EXTRA/"waiting.json",dict(remaining=pending,time=t.now()))
            time.sleep(5)
            continue
        current=ready[0]
        resume(data,*current)
        pending.remove(current)
        torch.cuda.empty_cache()
    record(EXTRA/"complete.json",dict(count=18,exit=0,additional_updates=18*1024))


if __name__=="__main__":
    EXTRA.mkdir(parents=True,exist_ok=True)
    with locked(EXTRA/"driver"):
        run()
