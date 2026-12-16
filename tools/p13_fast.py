"""Measured common service budget. Secant approximation with no extra rollouts."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import p13_secant as sec
import p13_paced as paced
from p13_runtime import Observer
from p13_views import Engine,fam
from fork.p13_model import encode_inputs,costs

METHODS=("gn1","gn8","signed8","sec8","bridge8","plain8","rnn8","anchor8","unweighted8")
NETS=("bridge","plain","rnn","anchor","unweighted")
WORK=sec.WORK/"paced"
ORIGINAL=paced.episode


def fingerprint():
    return hashlib.sha256((sec.signature()+fam.digest(Path(__file__))+fam.digest(Path(paced.__file__))).encode()).hexdigest()


def readout(f):
    return encode_inputs(sec.directions({k:torch.as_tensor(f[k][None],dtype=torch.float32)
                  for k in ("rx","innovation","base","events","weight")}))


def episode(engine,d,i,scheduled,method,nets):
    early=method[:-1]
    use=early in NETS or early=="sec"
    def instantiate(*args,**kwargs):
        if use:
            kwargs["signed"]=False
        return Observer(*args,**kwargs)
    def choose(model,rx,target,net):
        nominal=model.update(rx)
        if not use:
            return nominal
        x=readout(model.features())
        if net is not None:
            delta,w=net(*x)
        else:
            delta=12.*torch.tanh(x[4].sum(-1).reshape(1,4,49,20)/12)
            w=x[3]
        score=costs(x[2],delta,w,torch.as_tensor(target[None],dtype=torch.float32))
        return int(score.argmin())//7
    with patch.multiple(paced,Observer=instantiate,select=choose):
        # sec8 shares the GN4 physical preparation. The closure above
        # evaluates the secant score instead of the uncorrected minimum.
        return ORIGINAL(engine,d,i,scheduled,"gn8" if method=="sec8" else method,nets)


@torch.inference_mode()
def verify():
    # Rebuild the first early decision independently, including the residual
    # weight update. The training code must not use full-window weights.
    torch.set_num_threads(1)
    engine=Engine(WORK/"check")
    fam._LIB=engine.lib.rollout
    d,commit=paced.pack(0,8,"repeat")
    expected=next(sec.converted("repeat"))
    expected=encode_inputs({k:torch.from_numpy(v) for k,v in expected.items()})
    errors=[]
    for i in range(64):
        rx=d["rx"][i]
        with Observer(engine,rx[:200],d["plan"][i],d["gain"][i],d["ref"][i],commit[i],
                      cut=200,signed=False) as m:
            m.prepare(0,0)
            early=paced.early_packets(commit[i],rx[200:-7])
            m.update(early)
            actual=readout(m.features())
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a[0],b[i],atol=1.e-4,rtol=1.e-5)
            errors.append((actual[3][0]-expected[3][i]).abs().max().item())
    print("PASS first 64 early decisions, max weight difference",max(errors))


def run(shard):
    with patch.multiple(paced,episode=episode,NETS=NETS,METHODS=METHODS,readers=sec.readers,
                        signature=fingerprint,WORK=WORK):
        paced.run(shard)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["check","0","1","2","3"])
    arg=cli.parse_args().action
    if arg=="check":
        verify()
    else:
        run(int(arg))
