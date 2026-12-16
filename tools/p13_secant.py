"""Early mixture controller. Use differences among 4 GN4 worlds as response directions."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from p13_train import (ROOT,read,STEPS,SEEDS,locked,record,digest,encode_inputs)
from p13_menu_views import OUT,read_menu
import p13_mismatch as mm
import p13_train as train
from fork.p13_common import CommonFork
from p13_net_io import restore

KINDS=("bridge","plain","unweighted","rnn","anchor")
WORK=OUT/"secant"
RUN=WORK/"models"


def signature():
    return hashlib.sha256((mm.signature()+digest(Path(__file__))).encode()).hexdigest()


def directions(f):
    # Each column compares a second world with the one being corrected.
    # The self column is zero. Rank cannot exceed three.
    x=dict(f)
    r=f["innovation"]
    y=f["base"][...,::10]
    x["A"]=r.movedim(1,-1)[:,None]-r.unsqueeze(-1)
    x["B"]=y.movedim(1,-1)[:,None]-y.unsqueeze(-1)
    return x


def early(f):
    # Reconstruct the first early update. Ignore all values, status and
    # readouts of the last 7 slots. Use only the previously issued commands.
    x=dict(f)
    x["rx"]=x["rx"].clone()
    x["rx"][:,-7:,1:]=0.
    x["rx"][:,-7:,4]=1.
    r=x["innovation"]=x["innovation"].clone()
    r[:,:,-7:]=0.
    ok=x["rx"][:,-17:-7,4]==0
    loss=(torch.sqrt(1.+r[:,:,-17:-7].double().square()/9.)-1.).sum(-1)
    recent=(loss*ok[:,None]).sum(-1)/(2*ok.sum(-1,keepdim=True)).clamp_min(1)
    w=1./((1.+10*x["score"])*(1.+10*recent))
    x["weight"]=(w/w.sum(1,keepdim=True)).float()
    return directions(x)


def converted(panel):
    source=read("validation") if panel=="V" else read_menu(panel)
    for block in source:
        x=early({k:torch.from_numpy(v) for k,v in block.items()})
        proj=encode_inputs(x)[4]
        x["signed"]=12.*torch.tanh(proj.sum(-1).reshape_as(x["signed"])/12.)
        yield {k:v.numpy() for k,v in x.items()}


def validate():
    source=next(read_menu("dev"))
    raw={k:torch.from_numpy(v[:8]).cuda() for k,v in source.items()}
    x=encode_inputs(early(raw))
    raw["rx"][:,-7:,1:]=float("nan")
    raw["innovation"][:,:,-7:]=float("nan")
    for k in ("weight","signed","A","B","truth"):
        raw[k].fill_(float("nan"))
    z=encode_inputs(early(raw))
    for a,b in zip(x,z):
        torch.testing.assert_close(a,b)
    print("PASS suffix and label masking; legacy derivatives and weights ignored",flush=True)


@contextmanager
def readers():
    with patch.multiple(mm.io,TrustFork=CommonFork,KINDS=KINDS,RUN=RUN,current_signature=signature):
        yield


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    validate()
    with patch.object(train,"read",lambda split,pilot:converted(split)):
        data=train.load_tensors("dev")
        valid=train.load_tensors("V")
    sig=signature()
    with patch.object(train,"TrustFork",CommonFork):
        for seed in SEEDS:
            for key in KINDS:
                folder=RUN/f"{key}_{seed}"
                with locked(folder):
                    train.train_one(key,seed,data,valid,sig,folder)
                torch.cuda.empty_cache()
        record(WORK/"models.done",dict(signature=sig,kinds=KINDS,seeds=SEEDS,exit=0))
    del data,valid
    labels=["gn","signed"]+[f"{k}_{s}" for k in KINDS for s in SEEDS]
    class Target:
        def __truediv__(self,filename):
            return ROOT/"results"/filename.replace("p13_net_","p13_secant_")
    with (readers(),patch.multiple(mm.infer,KINDS=KINDS,LABELS=labels,RUN=RUN,OUT=Target(),WORK=RUN,
              read=lambda split:converted("V"),read_fresh=lambda:converted("repeat"))):
        mm.infer.main()


if __name__=="__main__":
    with locked(RUN/"inference"):
        run()
