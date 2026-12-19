"""Extra feedback on previously opened 2/4/8-pass panels; no new model selection."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import p15_roll as r
from p15_exposure import FOLDER,SPLITS,SIZES,KINDS,SEEDS,active,file
from p15_data import fam,WORK,OUT
from p15_tables import hash_file

ARMS=[f"{method}_{size}_{kind}_{s}" for method in ("eight","coupled") for size in SIZES
                 for kind in KINDS for s in SEEDS]
NAMES=["gn4","signed",*ARMS]


def cfg(panel):
    assert fam.digest(FOLDER/"evaluation.lock")==hash_file(OUT/"p15_depth_receipt.json")
    return dict(sha=hash_file(Path(__file__)),lock=fam.digest(FOLDER/"evaluation.lock"),
          panel=panel,parents=32,seed=list(SEEDS),root=SPLITS[panel][0],timed=False,hardware=False,names=NAMES)


def load_networks():
    import torch
    from fork.p15_world import WorldFork
    from fork.p15_coupled import Coupled
    m=json.loads((FOLDER/"evaluation.lock").read_text())
    nets=[]
    for name in ARMS:
        version,size,kind,s=name.split("_")
        k=f"{size}_{kind}_{s}"
        path=file(version,k)
        key="models" if version=="eight" else "coupled"
        assert m[key][k]["checkpoint"]==fam.digest(path)
        model=(WorldFork if version=="eight" else Coupled)(size,kind)
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["step"]==(8192 if version=="eight" else 1024)
        model.load_state_dict(state["net"])
        del state
        nets.append(model.cuda().eval())
    return nets


def run(panel,shard):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    e=r.engine()
    folder=FOLDER/"roll"/panel
    g=cfg(panel)
    meta=json.loads((folder/"plant.done").read_text())
    assert meta==dict(config=g,sha=hash_file(folder/"plant.npz"),exit=0)
    with np.load(folder/"plant.npz",allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    owner=folder/str(shard)
    with r.locked(owner),torch.inference_mode():
        nets=load_networks()
        for first in range(32*shard,256,128):
            path=folder/f"run_{first:03d}.npz"
            marker=path.with_suffix(".done")
            tag=dict(config=g,first=first,exit=0)
            if marker.is_file():
                assert json.loads(marker.read_text())==dict(tag,sha=hash_file(path))
                continue
            r.record(owner/"heartbeat.json",dict(updated=r.now(),first=first))
            result=r.batch(e,d,first,nets)
            np.savez(path,**result)
            r.record(marker,dict(tag,sha=hash_file(path)))
            print(panel,shard,first+32,"checked",result["actions"].size,flush=True)
        r.record(owner/"complete.json",dict(exit=0,config=g,shard=shard))


def main(action,shard):
    for panel in SPLITS:
        with patch.multiple(r,FOLDER=FOLDER/"roll"/panel,ROOT_SEED=SPLITS[panel][0],PANEL=panel,
                    NAMES=NAMES,MODELS=ARMS,freeze=lambda:cfg(panel)):
            if action=="data":
                with active():
                    r.data()
            else:
                run(panel,shard)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("data","run"))
    cli.add_argument("--shard",type=int,choices=range(4))
    a=cli.parse_args()
    main(a.action,a.shard)
