"""Train on HM development, inspect V, then evaluate frozen weights on HM repeat 0..511."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
import p13_train as train
import p13_net_io as io
import p13_infer as infer
from p13_menu_views import read_menu,OUT,tag
from p13_train import locked,record,digest,ROOT,SEEDS
from fork.p13_common import KINDS,CommonFork

MODELS=OUT/"models"


def signature():
    files=[Path(__file__),ROOT/"tools/fork/p13_common.py"]
    files.extend(sorted((OUT/"dev").glob("*.done")))
    return hashlib.sha256((train.fingerprint()+"".join(digest(p) for p in files)).encode()).hexdigest()


def check(data):
    x=tuple(v[:5] for v in data)
    for kind in KINDS:
        torch.manual_seed(5101)
        model=CommonFork(kind).cuda()
        d,w=model(*x[:5])
        torch.testing.assert_close(d,12*torch.tanh(x[4].sum(-1).reshape_as(d)/12))
        torch.testing.assert_close(w,x[3],atol=1.e-6,rtol=1.e-6)
        train.objective(x[2],d,w,x[5],x[6],kind).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        assert torch.isfinite(norm) and norm>0
        with torch.no_grad():
            for head in (model.translate,model.quality,model.trust):
                head[-1].weight.normal_(std=.1)
            d,w=model(*x[:5])
            ids=[12,7,7,0,24]
            tok,e,y,p,b=x[:5]
            proj=b.reshape(5,4,49,20,12)
            z,u=model(tok,e[:,:,ids],y[:,:,ids],p,proj[:,:,ids].flatten(2,3))
            torch.testing.assert_close(z,d[:,:,ids],rtol=1.e-5,atol=3.e-5)
            torch.testing.assert_close(u,w)
            assert (d[:,:,:,0].reshape(5,4,7,7)-d[:,:,:,0].reshape(5,4,7,7)[:,:,:,:1]).abs().max()<.0001
            assert d.abs().max()<=36 and torch.count_nonzero(d[:,:,0,0])==0
            future=e.clone()
            future[:,:,:,8:]+=1.
            changed,c=model(tok,future,y,p,b)
            torch.testing.assert_close(changed[:,:,:,:8],d[:,:,:,:8])
            torch.testing.assert_close(c,w)
            if kind=="anchor":
                assert torch.count_nonzero(d[:,:,0])==0
            else:
                assert torch.count_nonzero(d[:,:,0,1:])>0
        print("checked",kind,flush=True)


@contextmanager
def readers():
    with patch.multiple(io,TrustFork=CommonFork,KINDS=KINDS,RUN=MODELS,current_signature=signature):
        yield


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    valid=train.load_tensors("validation")
    with patch.object(train,"read",lambda split,pilot:read_menu("dev")):
        data=train.load_tensors("dev")
    check(data)
    sig=signature()
    with patch.object(train,"TrustFork",CommonFork):
        for seed in SEEDS:
            for kind in KINDS:
                path=MODELS/f"{kind}_{seed}"
                with locked(path):
                    train.train_one(kind,seed,data,valid,sig,path)
                torch.cuda.empty_cache()
    del data,valid
    labels=["gn","signed"]+[f"{k}_{s}" for k in KINDS for s in SEEDS]
    class Target:
        def __truediv__(self,filename):
            return ROOT/"results"/filename.replace("p13_net_","p13_mismatch_")
    record(OUT/"models.done",dict(signature=sig,train=tag("dev"),seeds=SEEDS,kinds=KINDS,exit=0))
    with (readers(),patch.multiple(infer,KINDS=KINDS,LABELS=labels,RUN=MODELS,OUT=Target(),
            WORK=MODELS,read_fresh=lambda:read_menu("repeat"))):
        infer.main()


if __name__=="__main__":
    with locked(MODELS/"inference"):
        run()
