"""Paired deployment test holding the core count and feedback cutoff fixed at 1 and 200."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import p14_runner as r
from p14_vector import vector,signature

ARMS=("gn","fork","plain","gru")
DEST=r.WORK/"onecore"


def run(shard):
    assert os.environ["OMP_THREAD_LIMIT"]=="1"
    assert json.loads((r.WORK/"vector/match.json").read_text())["code"]==signature()
    folder=DEST/str(shard)
    with r.locked(folder):
        stock=r.module()
        device=[r.make_engine(stock),r.make_engine(vector())]
        r.fam._LIB=stock.rollout
        models=[{k:r.Native(e.lib,k,r.SEED,r.WORK/"exact") for k in ARMS[1:]} for e in device]
        cfg=dict(root=14121652,shard=shard,cut=200,seed=r.SEED,driver=r.fam.digest(Path(__file__)),
                 controller=r.fam.digest(Path(r.__file__)),methods=list(ARMS),vector=signature(),workers=1,
                 models={k:v.sha for k,v in models[0].items()},hardware=False)
        assert cfg["models"]=={k:v.sha for k,v in models[1].items()}
        d,u=r.source("eval",8*shard,8)
        def score(i,k):
            backend=int(k//4)
            arm=r.NAMES.index(ARMS[k%4])
            return r.paced(device[backend],d,i,u[i],models[backend],14121652,arm)
        for k in range(8):
            score(0,k)
        for off in range(0,64,8):
            first=64*shard+off
            dest=folder/f"block_{first:03d}.npz"
            marker=dest.with_suffix(".done")
            tag=dict(config=cfg,first=first,exit=0)
            if marker.exists():
                assert json.loads(marker.read_text())==dict(tag,sha=r.fam.digest(dest))
                continue
            rows=[]
            for i in range(off,off+8):
                r.record(folder/"heartbeat.json",dict(index=64*shard+i,updated=r.now()))
                order=np.random.default_rng([14121701,64*shard+i]).permutation(8)
                observed={k:score(i,k) for k in order}
                rows.append(tuple(map(np.stack,zip(*(observed[k] for k in range(8))))))
            trace,y=map(np.stack,zip(*rows))
            raw={k:d[k][off:off+8] for k in ("parent","plan","gain","rx","ref","params","cut")}
            r.confirm(raw,trace,y)
            rms=np.sqrt(((y-raw["ref"][:,None])**2).mean(-1))*1.e3
            np.savez(dest,trace=trace,rms=rms,y=y,ref=raw["ref"])
            r.record(marker,dict(tag,sha=r.fam.digest(dest)))
            print("onecore",first+8,"checked",rms.size,flush=True)
        r.record(folder/"final.done",dict(config=cfg,exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("shard",type=int,choices=range(4))
    run(cli.parse_args().shard)
