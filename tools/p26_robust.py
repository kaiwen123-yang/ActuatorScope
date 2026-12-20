"""Additional P26 branch-wise gradient check. Same forward model, order and labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
import p26_train as train
from p26_model import physical,observed,World,SEEDS
from p19_bench import digest

def bounded(root,a,x,net):
    pred=physical(root,a,x,net)
    # Only cap each parameter-path contribution; the probability head stays unchanged.
    def per_branch(g):
        norms=g.norm(dim=-1,keepdim=True)
        return g*((2./len(g))/norms.clamp_min(1.e-15)).clamp(max=1.)
    pred[3].register_hook(per_branch)
    return pred


def main():
    p=argparse.ArgumentParser()
    p.add_argument("p21",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    args=p.parse_args()
    root=args.work
    train.configure(args.seed)
    data=train.train_arrays(root,args.p21)
    sig=train.hashlib.sha256("".join(digest(root/k/f) for k in ("train","bank") for j in range(0,1024,32)
                      for f in [("batch_" if k=="train" else "train_")+f"{j:04d}.json"]).encode()).hexdigest()
    train.CODE={**train.CODE,"p26_robust.py":digest(Path(__file__))}
    train.World=lambda _:World("guided")
    train.physical=bounded
    train.fit(root,data,sig,"bounded",args.seed)


if __name__=="__main__":
    main()
