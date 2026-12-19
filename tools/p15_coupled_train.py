"""Identical 1,024-step comparison to AS-P15M with structural state propagation."""
import hashlib
from pathlib import Path
from unittest.mock import patch
import torch
import p15_train as t
from fork.p15_coupled import Coupled

MODELS=t.WORK/"coupled"
SIZES=("1440k","14400k")


def test(data):
    x,y=t.sample(data,torch.arange(16,device="cuda"),torch.arange(8,device="cuda").expand(16,8))
    for k in t.BASE:
        net=Coupled("1440k",k).cuda()
        out=net(x)
        loss=t.objective(out,y,k)
        grad=torch.autograd.grad(out[0].square().mean(),(out[2],out[3],net.input.weight,net.evolve[0].weight),
                                 retain_graph=True)
        assert all(g.isfinite().all() and g.abs().sum()>0 for g in grad)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        with torch.no_grad():
            order=[0,3,3,2,6]
            shifted=t.branch_slice(x,order)
            same=net(shifted)[0]
            torch.testing.assert_close(same,out[0][:,:,order],rtol=2.e-5,atol=3.e-4)
            shifted["ev"][:,:,:,10:]+=.4
            later=net(shifted)[0]
            torch.testing.assert_close(later[...,:100],same[...,:100])
            assert (later[...,100:]-same[...,100:]).abs().max()>.0001
            assert (net(x,disable_state=True)[0]-out[0]).abs().max()>.001
        print("PASS",k,"init gradient",grad[0].abs().mean().item(),flush=True)


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    sig=hashlib.sha256((t.signature()+t.fam.digest(Path(__file__))+t.fam.digest(
             t.ROOT/"tools/fork/p15_coupled.py")).encode()).hexdigest()
    data=t.matrices("train")
    test(data)
    with patch.multiple(t,MODELS=MODELS,WorldFork=Coupled,signature=lambda:sig):
        for s in t.SEEDS:
            for size in SIZES:
                for k in t.BASE:
                    folder=MODELS/f"{size}_{k}_{s}"
                    with t.locked(folder):
                        t.train_one(data,size,k,s)
                    torch.cuda.empty_cache()
    t.record(MODELS/"complete.json",dict(exit=0,models=18,source=sig))


if __name__=="__main__":
    with t.locked(MODELS/"driver"):
        run()
