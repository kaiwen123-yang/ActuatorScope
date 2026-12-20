"""Exploratory budget match to P11: 1000 steps with identical training labels and batch order."""
import argparse
from pathlib import Path
import torch,numpy as np
from torch import nn
import p26_public as b
from unittest.mock import patch

STEPS=1000

def normalize(rows):
    x=b.panel.cat(rows,"seq")
    y=b.panel.cat(rows,"y")
    mu=x.mean((0,1));sd=x.std((0,1));sd[sd<1e-9]=1.
    scale=max(np.mean(y*y)**.5,1e-9)
    def feature(a):
        return torch.tensor((a-mu)/sd,dtype=torch.float32)
    return feature(x),torch.tensor(y/scale,dtype=torch.float32),feature,scale


def train(x,y,mode,seed):
    torch.manual_seed(seed)
    net=b.Bridge(x.shape[2],y.shape[2])
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    batches=torch.randint(len(x),(STEPS,64),generator=torch.Generator().manual_seed(seed))
    for ix in batches:
        cost=(net(x[ix],mode)-y[ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    return net.eval()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("public",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--worker",type=int,required=True,choices=range(5))
    a=p.parse_args()
    a.raw=a.public/"P11";a.na=a.public/"NAD"
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with patch.multiple(b,UPDATES=STEPS,MODES=("direct","drive"),train_model=train,setup=normalize):
        for name in b.GROUPS[a.worker]:
            b.evaluate(name,a)
