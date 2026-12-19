"""Fixed new root after observing a small 32-parent eight-pass tracking contrast."""
import argparse
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np
import p15_roll as r
import p15_final_roll as fr
from p15_tables import OUT,hash_file

ROOT_SEED=15121911
N=128
SHARDS=8
FOLDER=r.WORK/"feedback_replica"
KEYS=[k for k in fr.ARMS if k.startswith("eight_")]
NAMES=["gn4","signed",*KEYS]


def cfg():
    return dict(driver=hash_file(Path(__file__)),input=hash_file(Path(r.__file__)),
              weights=hash_file(OUT/"p15_depth_receipt.json"),root=ROOT_SEED,
              parents=N,seeds=[5101,5102,5103],methods=NAMES,cut=200,primary="eight_1440k_fork",
              reference="gn4",paired=True,hardware=False,timed=False)


def run(shard):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    config=cfg()
    source=FOLDER/"plant.npz"
    assert json.loads(source.with_suffix(".done").read_text())==dict(config=config,sha=hash_file(source),exit=0)
    with np.load(source,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    engine=r.engine()
    owner=FOLDER/f"worker_{shard}"
    with r.locked(owner),torch.inference_mode(),patch.object(fr,"ARMS",KEYS):
        models=fr.load_networks()
        for i in range(32*shard,N*8,32*SHARDS):
            out=FOLDER/f"run_{i:04d}.npz"
            marker=out.with_suffix(".done")
            tag=dict(config=config,part=i,exit=0)
            if marker.exists():
                assert json.loads(marker.read_text())==dict(tag,sha=hash_file(out))
                continue
            r.record(owner/"heartbeat.json",dict(first=i,updated=r.now()))
            result=r.batch(engine,data,i,models)
            np.savez(out,**result)
            r.record(marker,dict(tag,sha=hash_file(out)))
            print(shard,i+32,"paths",len(KEYS)+2,"distinct",result["nodes"].sum(),flush=True)
        r.record(owner/"final.done",dict(config=config,exit=0,shard=shard))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","data","roll"))
    cli.add_argument("--shard",choices=range(SHARDS),type=int)
    a=cli.parse_args()
    path=FOLDER/"protocol.json"
    if a.stage=="freeze":
        FOLDER.mkdir(exist_ok=True,parents=True)
        assert not (FOLDER/"plant.npz").exists()
        r.record(path,cfg())
        print("frozen",hash_file(path))
    else:
        assert json.loads(path.read_text())==cfg()
        with patch.dict(r.SPLITS,{"replica":(ROOT_SEED,N)}),patch.multiple(
             r,FOLDER=FOLDER,ROOT_SEED=ROOT_SEED,PANEL="replica",N=N,NAMES=NAMES,MODELS=KEYS,freeze=cfg):
            if a.stage=="data":
                r.data()
            else:
                run(a.shard)
