"""Whole-trajectory labels under seven first actions followed by GN4 replanning."""
import json
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from p14_data import WORK,pack,read,code,config,locked,record,now,fam,SPLITS,SOURCE
from p14_cause_api import generate,library

FOLDER=WORK/"interventions"


def cfg(split):
    return dict(source=config(split),intervention={p.name:fam.digest(p) for p in (
                    Path(__file__),SOURCE.with_name("p14_cause_api.py"),SOURCE.with_name("p14_cause_core.cpp"))},
                noise_root=111216)


def values(split):
    meta=cfg(split)
    blocks=[]
    for i in range(0,SPLITS[split][1],4):
        part=FOLDER/split/f"part_{i:04d}.npz"
        marker=json.loads(part.with_suffix(".done").read_text())
        assert marker==dict(config=meta,first=i,exit=0,sha=fam.digest(part))
        with np.load(part) as f:
            blocks.append(f["q"])
    return np.concatenate(blocks)


def run(split,shard,nparts,workers):
    n=SPLITS[split][1]
    assert n%(4*nparts)==0 and 0<=shard<nparts
    folder=FOLDER/split
    marker=folder/f"worker_{shard}"
    meta=cfg(split)
    with locked(marker):
        lib=library(FOLDER/"build")
        base=read(split)
        for i in range(shard*n//nparts,(shard+1)*n//nparts,4):
            path=folder/f"part_{i:04d}.npz"
            done=path.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(config=meta,first=i,exit=0,sha=fam.digest(path))
                continue
            record(marker/"heartbeat.json",dict(updated=now(),begin=i))
            t=monotonic()
            d,commit=pack(split,i,4)
            z=generate(lib,d,commit,workers=workers,noise_root=111216)
            sl=slice(8*i,8*i+32)
            np.testing.assert_array_equal(z["gn_pair"]//7,base["action"][sl])
            np.testing.assert_allclose(z["gn_rms"],base["rms"][sl],atol=1.e-9,rtol=0)
            np.savez(path,q=z["q"],nodes=z["nodes"])
            record(done,dict(config=meta,first=i,exit=0,sha=fam.digest(path)))
            print(split,i+4,"seconds",round(monotonic()-t,2),int(z["nodes"].sum()),flush=True)
        record(marker/"final.done",dict(config=meta,shard=shard,nparts=nparts,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=("train","cal"))
    cli.add_argument("shard",type=int)
    cli.add_argument("parts",type=int)
    cli.add_argument("workers",type=int)
    a=cli.parse_args()
    run(a.split,a.shard,a.parts,a.workers)
