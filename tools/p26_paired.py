"""Four-epoch, grouped-mechanism experiment. Model inputs remain per history."""
from pathlib import Path
from unittest.mock import patch
import argparse,hashlib
import torch
import numpy as np
import p26_train as t
from p26_model import SEEDS,World,physical,loss,train_arrays,tensor
from p26_robust import bounded
from p19_bench import digest

KINDS=("longvote","longjoint","interaction")
STEPS=1024


def grouping(seed):
    rng=np.random.default_rng(seed+26121)
    ids=np.concatenate([(8*rng.permutation(1024)[:,None]+np.arange(8)).reshape(256,32)
                        for _ in range(4)])
    for x in ids.reshape(4,-1):np.testing.assert_array_equal(np.sort(x),np.arange(8192))
    assert np.all(ids.reshape(-1,4)%4==np.arange(4))
    return ids


def objective(a,pred,kind):
    base=loss(a,pred,"guided")
    if kind!="interaction":return base
    err=(pred[0][...,0]-tensor(a["y"])[...,0])/.02
    dq=(err[:,1:]-err[:,:1]).reshape(-1,4,6,40)
    gap=dq[:,1:]-dq[:,:1]
    return base+.75*(gap.square().mean((2,3))+1.e-8).sqrt().mean()


def architecture(name):
    return World("vote" if name=="longvote" else "guided")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--worker",type=int,choices=range(6),required=True)
    a=p.parse_args()
    t.configure(SEEDS[0])
    arrays=train_arrays(a.root,a.source)
    sig=hashlib.sha256("".join(digest(a.root/k/f) for k in ("train","bank") for j in range(0,1024,32)
                      for f in [("batch_" if k=="train" else "train_")+f"{j:04d}.json"]).encode()).hexdigest()
    code={**t.CODE,"p26_paired.py":digest(Path(__file__)),"p26_robust.py":digest(Path(__file__).with_name("p26_robust.py"))}
    tasks=[(k,s) for k in KINDS for s in SEEDS]
    for kind,seed in tasks[a.worker::6]:
        with patch.multiple(t,CODE=code,STEPS=STEPS,order=grouping,loss=objective,World=architecture,
                            physical=physical if kind=="longvote" else bounded):
            t.fit(a.root,arrays,sig,kind,seed)


if __name__=="__main__":
    main()
