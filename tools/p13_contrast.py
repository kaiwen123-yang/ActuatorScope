"""Evaluate posterior routing with P13N's data, optimizer and terminal-step rule."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import torch
import p13_train as train
from p13_train import WORK,ROOT,RUN,SEEDS,STEPS,record,locked,digest
import p13_infer as infer
import p13_net_io as io
from fork.p13_contrast import KINDS,EvidenceFork

RUN_X=WORK/"posterior"


def signature():
    files=[Path(__file__),ROOT/"tools/fork/p13_contrast.py"]
    return hashlib.sha256((train.fingerprint()+"".join(digest(p) for p in files)).encode()).hexdigest()


def check(train_data):
    x=tuple(item[:6] for item in train_data)
    for kind in KINDS:
        torch.manual_seed(SEEDS[0])
        model=EvidenceFork(kind).cuda()
        d,w=model(*x[:5])
        raw=12*torch.tanh(x[4].sum(-1).reshape_as(d)/12)
        torch.testing.assert_close(d,raw)
        torch.testing.assert_close(w,x[3],rtol=1.e-5,atol=1.e-6)
        train.objective(x[2],d,w,x[5],x[6],kind).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        assert torch.isfinite(grad) and grad>0
        with torch.no_grad():
            model.quality[-1].weight.normal_(std=.1)
            model.trust[-1].weight.normal_(std=.1)
            d,w=model(*x[:5])
            perm=[2,0,3,1]
            r,p=model(*(a[:,perm] for a in x[:5]))
            torch.testing.assert_close(r,d[:,perm],atol=3.e-5,rtol=1.e-5)
            torch.testing.assert_close(p,w[:,perm])
            ids=[0,22,22,47,18]
            tok,e,y,prior,proj=x[:5]
            q=proj.reshape(6,4,49,20,12)
            a,b=model(tok,e[:,:,ids],y[:,:,ids],prior,q[:,:,ids].flatten(2,3))
            torch.testing.assert_close(b,w)
            torch.testing.assert_close(a,d[:,:,ids],rtol=1.e-5,atol=2.e-5)
            assert d[:,:,0].abs().max()==0
        print("passed world permutation, plan duplication, initialization and gradient",kind)


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    train_data=train.load_tensors("train")
    valid=train.load_tensors("validation")
    check(train_data)
    sig=signature()
    # Bind the new constructor only inside this process. The original N
    # constructor, byte hashes and training artifacts stay unchanged.
    with patch.object(train,"TrustFork",EvidenceFork):
        for seed in SEEDS:
            for kind in KINDS:
                folder=RUN_X/f"{kind}_{seed}"
                with locked(folder):
                    train.train_one(kind,seed,train_data,valid,sig,folder)
                torch.cuda.empty_cache()
    del train_data,valid
    labels=["gn","signed"]+[f"{k}_{s}" for k in KINDS for s in SEEDS]
    # Explicitly isolate output files as well as the alternate run directory.
    class Target:
        def __truediv__(self,filename):
            return ROOT/"results"/filename.replace("p13_net_","p13_posterior_")
    with (patch.multiple(io,TrustFork=EvidenceFork,KINDS=KINDS,RUN=RUN_X,current_signature=lambda:sig),
          patch.multiple(infer,KINDS=KINDS,LABELS=labels,RUN=RUN_X,OUT=Target(),WORK=RUN_X)):
        infer.main()


if __name__=="__main__":
    with locked(RUN_X/"inference"):
        run()
