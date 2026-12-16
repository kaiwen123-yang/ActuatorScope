"""Start/resume staged training at a verified prefix, retaining prior results."""
import argparse
import json
import os
from pathlib import Path
import time
import hashlib
import traceback

import torch
from p11_train import (RUN, SEEDS, BATCH, VARIANTS, batches, checkpoint, digest,
                       fingerprint, locked, now, record, tensors, train)

# First three rails include the comparisons needed to start the decision audit.
ORDER = ("fork","transformer","static","gru","naid","mlp","ssm","features80","features91",
         "no_bias","shuffle","physical_only","no_time","no_id","no_fork","no_expert",
         "no_innovation","no_radii","no_delta","short","common","event_only",
         "no_time_source","single","naid_full")
assert set(ORDER)==set(VARIANTS) and len(ORDER)==len(VARIANTS)


def promote(name,seed,prefix,steps,path,sig):
    prior = path.parent/f"{name}_{seed}_{prefix}"
    if (path/"last.pt").exists() or not (prior/"train.done").exists():
        return
    old = json.loads((prior/"train.done").read_text())
    assert old["inputs_sha"]==sig and old["exit_code"]==0 and old["step"]==prefix
    assert old["model"]==name and old["seed"]==seed and not old["eager"]
    assert all(digest(prior/f)==h for f,h in old["outputs"].items())
    schedule = batches(seed,steps).astype("<i8")
    sha = lambda obj:hashlib.sha256(obj).hexdigest()
    assert sha(schedule[:prefix].tobytes())==old["sample_sha"]
    cfg = dict(model=name,seed=seed,inputs_sha=sig,sample_sha=sha(schedule.tobytes()),
               updates=steps,batch=BATCH,eager=False,torch_version=str(torch.__version__))
    signature = sha(json.dumps(cfg,sort_keys=True).encode())
    record(path/"prefix.json",dict(previous=old["config_sha"],prefix=prefix,
                                   new=signature,from_outputs=old["outputs"]))
    for key in ("best.pt","last.pt"):
        data = torch.load(prior/key,map_location="cpu",weights_only=True)
        assert data["config"]==old["config_sha"]
        data["config"] = signature
        checkpoint(path/key,data)
    print("EXTEND",name,seed,prefix,steps,flush=True)


def execute(rail, stages):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    sig = fingerprint()
    tr = tensors("train","cuda",True)
    val = tensors("validation","cuda",True)
    failures = []
    for steps in stages:
        for i,name in enumerate(ORDER):
            seed = SEEDS[(i+rail)%3]
            target = RUN/f"{name}_{seed}_{steps}"
            with locked(target):
                try:
                    prev = 500 if steps==2500 else 2500
                    if steps==20000 and not (RUN/f"{name}_{seed}_2500"/"train.done").exists():
                        raise ValueError("incomplete preceding run")
                    promote(name,seed,prev,steps,target,sig)
                    train(name,seed,tr,val,sig,steps,target,False)
                except Exception as exc:
                    traceback.print_exc()
                    record(target/("failed_"+str(time.time_ns())+".json"),
                           dict(exception=repr(exc),updated=now(),inputs_sha=sig))
                    failures.append(target.name)
            torch.cuda.empty_cache()
    if failures:
        raise SystemExit("failed "+str(failures))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--rail",type=int,choices=range(3),required=True)
    cli.add_argument("--stage",type=int,choices=(2500,20000))
    args = cli.parse_args()
    execute(args.rail,[args.stage] if args.stage else [2500,20000])
