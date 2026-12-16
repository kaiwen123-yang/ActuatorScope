"""Fresh development root; reuse the primary window driver, including measured ordering."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import p14_window as win
from p14_data import SPLITS,WORK,record,now,locked,fam
from p14_runner import source,confirm

ROOT_SEED=14121653
DEST=WORK/"window_repeat"


def run(shard):
    cfg=win.config
    def signature(name):
        return dict(cfg(name),replica=fam.digest(Path(__file__)))
    with patch.dict(SPLITS,{"eval":(ROOT_SEED,64)}),patch.multiple(
              win,DEST=DEST,ROOT_SEED=ROOT_SEED,config=signature):
        win.run(shard)
        # Original root already has 200-cut ideal outputs. This new root
        # needs a separate late-cutoff reference, with no use of earlier labels.
        directory=DEST/str(shard)
        meta=json.loads((directory/"final.done").read_text())
        with locked(directory/"late"):
            lib=win.module()
            e=win.make_engine(lib)
            nets={k:win.Native(lib,k,win.SEED,WORK/"exact") for k in win.METHODS[1:]}
            assert meta["config"]["models"]=={k:v.sha for k,v in nets.items()}
            for i in range(shard*8,shard*8+8,4):
                path=directory/f"late_ideal_{8*i:03d}.npz"
                marker=path.with_suffix(".done")
                tag=dict(config=meta["config"],first=8*i,profile="late_ideal",exit=0)
                if marker.is_file():
                    assert json.loads(marker.read_text())==dict(tag,sha=fam.digest(path))
                    continue
                record(directory/"late/heartbeat.json",dict(first=i,time=now()))
                d,u=source("eval",i,4)
                q=[]
                for j in range(32):
                    pair=[win.run_one(e,d,u[j],j,200,k,nets,False) for k in win.METHODS]
                    q.append(tuple(map(np.stack,zip(*pair))))
                tr,y=map(np.stack,zip(*q))
                confirm(d,tr,y)
                cost=1000*np.sqrt(((y-d["ref"][:,None])**2).mean(-1))
                np.savez(path,rms=cost,trace=tr,y=y,ref=d["ref"])
                record(marker,dict(tag,sha=fam.digest(path)))
                print(shard,"late_ideal",8*i+32,"checked",cost.size,flush=True)
            record(directory/"late/final.done",meta)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("worker",type=int,choices=range(4))
    worker=cli.parse_args().worker
    for shard in (worker,worker+4):
        run(shard)
