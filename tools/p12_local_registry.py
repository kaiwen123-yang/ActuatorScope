"""Create a fresh local registry for an independent re-training. Never alter the public locks."""
import argparse
import csv
import json
from pathlib import Path

import torch
import p12_evaluate as evaluation
from p12_learn import RUN,STEPS,SEEDS,VARIANTS,signature
from p11_dag import record,locked
from p11_family import digest,ROOT

LOCAL = RUN.parent/"independent"


def register(out):
    sig = signature()
    jobs = []
    for name in sorted(VARIANTS):
        for seed in SEEDS:
            folder = RUN/f"{name}_{seed}"
            meta = json.loads((folder/"train.done").read_text())
            assert meta["step"]==STEPS and meta["exit"]==0
            assert meta["config"]["kind"]==name and meta["config"]["seed"]==seed
            assert all(meta["config"][k]==v for k,v in sig.items())
            assert all(digest(folder/k)==h for k,h in meta["hashes"].items())
            q = torch.load(folder/"last.pt",weights_only=True,map_location="cpu")
            assert {int(s["step"]) for s in q["opt"]["state"].values()}=={STEPS}
            jobs.append(dict(model=name,seed=seed,sample=meta["config"]["sample"],last=meta["hashes"]["last.pt"],
                             prediction=meta["hashes"]["final.npz"],preselected=meta["hashes"]["best.pt"]))
    obj = dict(steps=STEPS,models=jobs,primary="last",seeds=list(SEEDS),evaluation="validation, repeat/ext 0/16/24")
    if out.exists():
        assert json.loads(out.read_text())==obj
    else:
        record(out,obj)
    print("Independent registry",digest(out),len(jobs),"jobs")


def write_local(name,rows):
    path = LOCAL/("p12_"+name+".csv")
    with path.open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(row)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("register","validation","freeze","transfer"))
    mode = p.parse_args().phase
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with locked(LOCAL):
        evaluation.REGISTRY = LOCAL/"registry.json"
        evaluation.table = write_local
        if mode=="register":
            register(evaluation.REGISTRY)
        elif mode=="freeze":
            evaluation.freeze()
        else:
            evaluation.score(mode=="transfer")
