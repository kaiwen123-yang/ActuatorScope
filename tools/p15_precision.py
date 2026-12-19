"""Stage-two ablations prompted by development-only dispersion. Continuation, not a reset."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
import p15_train as t
from p15_extend import longer
from fork.p15_world import WorldFork,objective,costs,rms

DIR=t.WORK/"precision"
VARIANTS=("robust","energy","quality","misroute","plain","gru")
SPECS={"1440k":VARIANTS,"14400k":("robust","plain","gru")}


def base_kind(kind):
    return kind if kind in ("plain","gru") else "fork"


class ReliableWorld(WorldFork):
    def __init__(self,size,kind):
        super().__init__(size,base_kind(kind))
        self.variant=kind

    def forward(self,x):
        if self.variant in ("robust","quality","misroute"):
            # A large sensitivity is not enough: suppress noisy recent evidence.
            # Normalize within each plan at its own effective time. No labels,
            # other unexecuted branch measurements or future events are used.
            residual=4.*x["features"][...,2:4].float().mean(-1)
            adjust=1./(1.+residual.square())
            info=x["info"].float().expm1().clamp_min(0.)*adjust[:,:,None,None]
            displacement=x["influence"].float()
            consistency=displacement.sum(-1,keepdim=True).abs()/(displacement.abs().sum(-1,keepdim=True)+1.e-4)
            gain=info/(info.mean(-1,keepdim=True)+1.e-5)
            bias=(.25+.75*consistency)*gain.log1p()
            if self.variant=="misroute":
                bias=bias.roll(3,-1)
            x=dict(x,info=bias)
        return super().forward(x)


def score_distribution(y,w,truth):
    empirical=(rms(y-truth[:,None])*w[:,:,None]).sum(1)
    # The weighted diagonal terms in the pairwise sum are zero.
    for i in range(4):
        for j in range(i):
            empirical=empirical-(w[:,i]*w[:,j])[:,None]*rms(y[:,i]-y[:,j])
    return empirical.mean()


def calibrated(result,target,kind):
    original=objective(result,target,base_kind(kind))
    if kind=="quality":
        return original
    y,_,_,_,w=result
    absolute=score_distribution(y,w,target["y"])
    relative=score_distribution(y[:,:,1:]-y[:,:,:1],w,target["y"][:,1:]-target["y"][:,:1])
    return original+.16*absolute+.2*relative


def run_one(data,size,kind,seed):
    base=t.MODELS/f"{size}_{base_kind(kind)}_{seed}"
    path=DIR/f"{size}_{kind}_{seed}"
    check=json.loads((base/"train.done").read_text())
    assert check["exit"]==0 and check["config"]==t.config(size,base_kind(kind),seed)
    assert check["checkpoint"]==t.fam.digest(base/"last.pt")
    lineage=hashlib.sha256((check["config"]["source"]+check["checkpoint"]+
                  t.fam.digest(Path(__file__))+t.fam.digest(Path(__file__).with_name("p15_extend.py"))).encode()).hexdigest()
    with t.locked(path),patch.multiple(t,MODELS=DIR,STEPS=2048,schedule=longer,signature=lambda:lineage,
                                       WorldFork=ReliableWorld,objective=calibrated):
        if not (path/"last.pt").exists():
            state=torch.load(base/"last.pt",map_location="cpu",weights_only=True)
            assert state["step"]==1024
            state["config"]=t.config(size,kind,seed)
            t.save(path/"last.pt",state)
            del state
            t.record(path/"origin.json",dict(sha=check["checkpoint"],step=1024))
        value=t.train_one(data,size,kind,seed)
        assert value["trace"][:8]==check["trace"]


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    data=t.matrices("train")
    for s in t.SEEDS:
        for size,kinds in SPECS.items():
            for k in kinds:
                run_one(data,size,k,s)
                torch.cuda.empty_cache()
    t.record(DIR/"complete.json",dict(exit=0,count=27,updates=27648))


if __name__=="__main__":
    with t.locked(DIR/"driver"):
        main()
