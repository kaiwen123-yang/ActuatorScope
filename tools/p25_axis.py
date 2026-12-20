"""Post-hoc one-at-a-time physical interventions. The new root is already open."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from p25_state import pc,load,propose,rollout,measure,SEEDS,digest,store_json,SETUP
FIELDS = ("delay","filter","speed","accel")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=cli.parse_args()
    torch.set_num_threads(1)
    lib=pc.native(a.folder)
    nets=load(a.work,a.seed)
    path=a.output/f"axis_{a.seed}.npz"
    assert not path.exists()
    allrows=[]
    for i in range(0,256,32):
        feat=a.folder/f"batch_{i:04d}.npz"
        target=a.folder/f"labels_{i:04d}.npz"
        meta=json.loads(feat.with_suffix(".json").read_text())
        assert meta==dict(cfg=SETUP,sha=digest(feat),target=digest(target))
        with np.load(feat,allow_pickle=False) as f:
            x={k:f[k] for k in f.files}
        p=x["p"]
        proposal=propose(nets,x,False)["full"]
        base=rollout(lib,x,p)
        choices=[]
        changes=[]
        for col in pc.PS[2:]:
            alt=p.copy()
            alt[:,:,col]=proposal[:,:,col]
            changes.append(np.mean(alt[:,:,col]!=p[:,:,col],axis=1))
            choices.append(rollout(lib,x,alt))
        with np.load(target,allow_pickle=False) as f:
            y={k:f[k] for k in f.files}
        if a.seed==SEEDS[0]:
            for j,col in enumerate(pc.PS[2:],2):
                alt=p.copy()
                alt[:,:,col]=y["theta"][:,None,j]
                changes.append(np.mean(alt[:,:,col]!=p[:,:,col],axis=1))
                choices.append(rollout(lib,x,alt))
        allrows.append(np.stack([np.column_stack([measure(v,base[2],y),c])
                                 for v,c in zip(choices,changes)]))
        print(i,a.seed,flush=True)
    np.savez_compressed(path,scores=np.concatenate(allrows,axis=1))


if __name__=="__main__":
    main()
