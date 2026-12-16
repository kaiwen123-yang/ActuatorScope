"""Compare HM neural and physical selectors on the same 128 parents as P13CM."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from p13_menu_views import pack,OUT,tag
import p13_mismatch as mm
import p13_neural_roll as roll
from p13_views import fam,Engine,locked,record,now

NETS=("bridge","anchor","plain","fixed","rnn")
METHODS=("gn","signed","consensus",*NETS)
ROOT=OUT/"rolling"


@torch.inference_mode()
def run(shard,pilot):
    torch.set_num_threads(1)
    seed=5101
    count=4 if pilot else 32
    start=32*shard
    assert json.loads((OUT/"models.done").read_text())["signature"]==mm.signature()
    dest=ROOT/f"shard_{shard}"
    with locked(dest),mm.readers(),patch.multiple(roll,N=len(METHODS),METHODS=METHODS,NETS=NETS):
        models={}
        cfg=dict(methods=list(METHODS),seed=seed,shard=shard,source=tag("repeat"),
                 driver=fam.digest(Path(__file__)),roller=fam.digest(Path(roll.__file__)),
                 fit=mm.signature(),nets={},hardware=False,real_time=False)
        for key in NETS:
            models[key],meta,_=mm.io.restore(key,seed)
            cfg["nets"][key]=meta["hashes"]["last.pt"]
        engine=Engine(dest/"build")
        fam._LIB=engine.lib.rollout
        d,commit=pack(start,count,"repeat")
        for i in range(0,count*8,32):
            off=i+8*start
            path=dest/f"part_{off:04d}.npz"
            done=path.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(config=cfg,begin=off,output=fam.digest(path),exit=0)
                with np.load(path) as z:
                    roll.verify(d,i,z["actions"],z["y"])
                continue
            record(dest/"heartbeat.json",dict(begin=off,updated=now()))
            t=perf_counter()
            a,late,y=map(np.stack,zip(*(roll.episode(engine,d,j,commit[j],models) for j in range(i,i+32))))
            roll.verify(d,i,a,y)
            ref=d["ref"][i:i+32]
            rms=np.sqrt(((y-ref[:,None])**2).mean(-1))*1000
            np.savez(path,actions=a,late=late,y=y,ref=ref,rms=rms)
            record(done,dict(config=cfg,begin=off,output=fam.digest(path),exit=0))
            print(shard,off+32,round(perf_counter()-t,2),rms.mean(0).round(4),flush=True)
        record(dest/("pilot.done" if pilot else "final.done"),dict(config=cfg,parents=count,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("shard",type=int,choices=range(4))
    cli.add_argument("--pilot",action="store_true")
    args=cli.parse_args()
    run(args.shard,args.pilot)
