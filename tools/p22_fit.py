"""P22. Conditional physics residuals for a fixed seven-command menu, offline only."""
from pathlib import Path
from unittest.mock import patch
import argparse
import torch
from torch import nn
import p21_train as t
from fork.p21_encoder import Encoder
from fork.p21_model import normalize,loss as original_loss
from p21_data import FEATURES
from p19_bench import digest

KINDS=("full","blind","ungated","no_bias","unpenalized","no_filter","matched","gru","prior_only")
HERE=Path(__file__).resolve().parent


class Conditional(nn.Module):
    def __init__(self,kind,size="base"):
        super().__init__()
        assert kind in KINDS and size=="base"
        self.kind=kind
        # Keep all readouts identical at initialization, including the GRU.
        backbone={"no_bias":"no_bias","ungated":"no_gate","matched":"matched","gru":"gru"}.get(kind,"guided")
        width=192
        self.encoder=Encoder(backbone,width,4,4)
        self.basis=nn.Sequential(nn.Linear(width+24,96),nn.SiLU(),nn.Linear(96,48))
        self.delta=nn.Linear(48,1,bias=False)
        self.coeff=nn.Linear(48,3*4,bias=False)
        self.register_buffer("bounds",torch.tensor([.35,.6,.9,.75,.5,.65]))
        self.register_buffer("range",torch.tensor([.035,1.,.55]))

    def forward(self,x):
        kind=self.kind
        p=normalize(x["params"])
        w=x["weights"]
        center=(w[...,None]*p).sum(1)
        displacement=p-center[:,None]
        spread=(w[...,None]*displacement.abs()).sum(1)
        e=x["info"].float().mean(-1).log1p()
        gate=e/(1+e)
        enc=self.encoder(x["rx"],x["info"])
        if kind=="gru":
            enc["context"]=enc["context"]*gate[...,None]
        live=(x["rx"][:,:,4]==0).any(-1,keepdim=True)
        if kind in ("ungated","matched"):
            gate=live.expand_as(gate).float()
        else:
            gate=gate*live
        # Two groups of prior features, evidence strength and a one-hot axis id.
        batch=p.shape[0]
        summary=torch.cat([center,spread],dim=1)
        if kind=="blind":
            summary=summary*0
        aux=torch.cat([summary,gate],dim=1)
        diag=torch.eye(6,device=p.device)[None].expand(batch,-1,-1)
        ctx=enc["context"]
        if kind=="prior_only":
            ctx=ctx*0
        feat=torch.cat([ctx,aux[:,None].expand(-1,6,-1),diag],dim=-1)
        hid=self.basis(feat)
        d=self.delta(hid).float().squeeze(-1).tanh()*self.bounds*gate
        # The same weights apply to all seven actions and all time instants.
        score=((displacement/(spread[:,None]+.12))*d[:,None]).sum(2)
        post=(w.clamp_min(1e-20).log()+1.25*score.tanh()).softmax(1)
        post=torch.where((gate.sum(1)==0)[:,None],w,post)
        worlds=x["world"]
        grid=(w[:,:,None,None,None]*worlds).sum(1)
        y=(post[:,:,None,None,None]*worlds).sum(1)
        contrast=y-y[:,:1]
        # Causal FIR on each physical effect, in physical ms on both grids.
        stride=1 if y.shape[2]==40 else 5
        def lag(n):
            count=n*stride
            return torch.cat([torch.zeros_like(contrast[:,:,:count]),contrast[:,:,:-count]],2)
        taps=torch.stack([contrast,contrast-lag(1),contrast-lag(3),contrast-lag(6)],-1)
        c=self.coeff(hid).float().reshape(batch,6,3,4)
        coef=.55*(c*gate[:,:,None,None]).mean(1).tanh()
        response=(coef[:,None,None]*taps).sum(-1)
        fix=self.range*(response/self.range).tanh()
        if kind=="no_filter":
            fix=fix*0
        return dict(y=y+fix,grid=grid,theta=center+d,center=center,weights=post,
                    gate=gate,attention=enc["attention"],coef=coef,penalty=kind!="unpenalized")


def loss(pred,b):
    def effect(y):
        z=(y-b["y"])[...,0]/.01
        return (((z[:,1:]-z[:,:1])**2).mean((1,2))+1e-8).sqrt()
    err=effect(pred["y"])
    ref=effect(pred["grid"])
    pa=(pred["theta"]-normalize(b["theta"])).abs()
    base=(pred["center"]-normalize(b["theta"])).abs()
    mask=b["mask"]
    reg=(pa*mask).sum()/mask.sum()
    excess=(err-ref).relu().mean()+(.5*((pa-base).relu()*mask).sum()/mask.sum())
    return original_loss(pred,b)+1.5*err.log1p().mean()+.75*reg+(.8 if pred["penalty"] else 0.)*excess


def config(root):
    cfg=t.settings(root)
    cfg.update(base=list(KINDS),small=[],p22=digest(Path(__file__)),trainer=digest(HERE/"p21_train.py"))
    return cfg


def fit(root,worker,pilot):
    cfg=config(root)
    data=t.train_arrays(root)
    with patch.object(t,"settings",lambda _:cfg),patch.object(t,"loss",loss),patch.object(t,"Actuator",Conditional):
        for kind in (("full","gru") if pilot else KINDS):
            t.train(root/"p22",data,("base",kind,t.SEEDS[worker]),pilot)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--worker",type=int,required=True,choices=range(3))
    cli.add_argument("--pilot",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.07)
    fit(args.root,args.worker,args.pilot)
