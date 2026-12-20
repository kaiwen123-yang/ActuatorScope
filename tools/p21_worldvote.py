"""Exploratory replacement of the P21F additive head by history-only world scoring."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import p21_train as t
from fork.p21_encoder import Encoder
from fork.p21_model import normalize,SIZES
from p21_eval import measures
from p21_data import read,FEATURES
from p19_bench import store_json,digest,require

VARIANTS=("guided","matched","plain","gru","no_bias","no_gate","unprojected","linear_vote")


class Voter(nn.Module):
    def __init__(self,kind,size):
        super().__init__()
        width,layers=SIZES[size]
        self.kind=kind
        self.encoder=Encoder("guided" if kind=="linear_vote" else kind,width,layers,4)
        self.delta=nn.Linear(width,1,bias=False)
        self.coeff=nn.Linear(width,24,bias=False)
        self.basis=nn.Sequential(nn.Linear(4,48),nn.SiLU(),nn.Linear(48,24))

    def forward(self,x):
        h=self.encoder(x["rx"],x["raw_info"] if self.kind=="unprojected" else x["info"])["context"]
        p=normalize(x["params"])
        prior=x["weights"]
        center=(p*prior[:,:,None]).sum(1)
        deviation=p-center[:,None]
        delta=self.delta(h).float().squeeze(-1).tanh()
        vote=(delta[:,None]*deviation).sum(-1)
        if self.kind!="linear_vote":
            # Six evidence queries contrast the same parameter across four worlds.
            desc=torch.stack([p,deviation,center[:,None].expand_as(p),
                              prior[:,:,None].expand_as(p)],-1)
            key=self.basis(desc).float()
            q=self.coeff(h).float()
            vote=vote+((key*q[:,None]).sum(-1)/24**.5).sum(-1)
        post=(prior.clamp_min(1.e-20).log()+2.*vote.tanh()).softmax(1)
        y=(post[:,:,None,None,None]*x["world"]).sum(1)
        return dict(y=y,weights=post,theta=center+delta)


def config(root):
    spec=t.settings(root)
    spec.update(small=[],base=list(VARIANTS),vote=digest(Path(__file__)))
    return spec


def run(root,worker):
    cfg=config(root)
    data=t.train_arrays(root)
    with patch.object(t,"settings",lambda _:cfg),patch.object(t,"Actuator",Voter):
        for k in VARIANTS:
            t.train(root/"vote",data,("base",k,t.SEEDS[worker]))


@torch.inference_mode()
def score(root,out):
    cfg=config(root)
    inp=read(root,"dev",[*FEATURES,"y","theta","score","ref"])
    data={k:torch.tensor(np.asarray(v),device="cuda",dtype=torch.float64 if k in ("score","ref")
                         else torch.float32) for k,v in inp.items()}
    names,stats,picks,runs=[],[],[],[]
    for kind in VARIANTS:
        for seed in t.SEEDS:
            name=f"base_{kind}_{seed}"
            folder=root/"vote"/"run"/name
            meta=json.loads((folder/"done.json").read_text())
            require(meta["cfg"]==dict(settings=cfg,name=name,order=hashlib.sha256(
                 t.ordering(seed).tobytes()).hexdigest()),"config")
            require(meta["steps"]==t.STEPS and meta["history"][-1][0]==t.STEPS
                    and meta["sha"]==digest(folder/"final.pt"),"terminal")
            model=Voter(kind,"base")
            model.load_state_dict(torch.load(folder/"final.pt",map_location="cpu",weights_only=True))
            model.cuda().eval()
            scores,chosen=[],[]
            for i in range(0,8192,128):
                b=model({k:data[k][i:i+128] for k in FEATURES})
                y=b["y"].double()
                pick=((y[...,0]-data["ref"][i:i+128,None]).square().mean(2)).argmin(1)
                chosen.append(pick)
                scores.append(measures(y,pick,b["theta"],{k:data[k][i:i+128]
                                       for k in ("score","y","theta")}))
            a=torch.cat(scores).cpu().numpy()
            a[:,[0,3]]*=1000
            require(np.isfinite(a).all(),"nonfinite")
            names.append(name)
            stats.append(a.astype(np.float32))
            picks.append(torch.cat(chosen).cpu().numpy().astype(np.uint8))
            runs.append(dict(name=name,sha=meta["sha"],params=meta["params"],order=meta["cfg"]["order"],
                             seconds=meta["seconds"],steps=meta["steps"]))
            print("PASS",name,flush=True)
    file=out/"p21_vote.npz"
    require(not file.with_suffix(".json").exists(),"existing file")
    np.savez_compressed(file,names=np.array(names),values=np.stack(stats),pick=np.stack(picks))
    store_json(file.with_suffix(".json"),dict(cfg=cfg,models=runs,sha=digest(file)))


def check():
    torch.manual_seed(21)
    b=dict(rx=torch.randn(4,240,8),params=torch.rand(4,4,6)+.01,
           weights=torch.rand(4,4).softmax(-1),info=torch.rand(4,6,24),
           raw_info=torch.rand(4,6,24),world=torch.rand(4,4,7,40,3))
    b["params"][:,:,0]*=.006
    b["rx"][:,:,4]=0.;b["rx"][:,:,3]=.002
    for k in VARIANTS:
        m=Voter(k,"small")
        out=m(b)
        new=m(dict(b,world=b["world"][:,[2,0,1,3]],params=b["params"][:,[2,0,1,3]],
                   weights=b["weights"][:,[2,0,1,3]]))
        torch.testing.assert_close(out["y"],new["y"])
        y=m(dict(b,world=b["world"].flip(2)))
        torch.testing.assert_close(y["weights"],out["weights"])
        torch.testing.assert_close(y["y"].flip(1),out["y"])
        (out["y"].square().mean()+out["theta"].square().mean()).backward()
        assert m.encoder.query.grad.abs().sum()>0
    print("PASS 8 voter controls, independent action and world permutation")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--worker",type=int,choices=range(3))
    cli.add_argument("--eval",type=Path)
    cli.add_argument("--check",action="store_true")
    a=cli.parse_args()
    torch.set_num_threads(1)
    if a.check:
        check()
    else:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.09)
        if a.eval:
            score(a.root,a.eval)
        else:
            require(a.worker is not None,"worker")
            run(a.root,a.worker)
