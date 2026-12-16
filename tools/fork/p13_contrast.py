"""AS-P13NX. Route temporal evidence to the posterior over fitted dynamics."""
import torch
from torch import nn
from fork.p13_model import TrustFork

KINDS = ("evidence","noenergy","shifted","average","recurrent","individual")


class EvidenceFork(TrustFork):
    def __init__(self,variant,width=32):
        assert variant in KINDS
        super().__init__("gru" if variant=="recurrent" else "projected",width)
        self.variant=variant
        self.contrast=nn.Linear(12,width,bias=False)
        self.route=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))

    def forward(self,tokens,events,base,prior,proj):
        b,m,n,t=events.shape[:4]
        # Hidden labels never enter the comparison. Only signals observed on
        # the single realized history and predictions of the four observers.
        valid=tokens[...,20]>0
        mechanistic=tokens[...,8:20]
        centered=mechanistic-mechanistic.mean(1,keepdim=True)
        cross=centered if self.variant!="individual" else mechanistic
        h=(self.embed(tokens)+self.contrast(cross)).flatten(0,1)+self.clock
        if self.variant=="recurrent":
            h=self.core(h)[0]
        else:
            h=self.core(h,valid.flatten(0,1))
        h=h.reshape(b,m,12,-1)
        # Historical separability: disagreement in normalized innovations and
        # in the signed per-block contribution to the parameter displacement.
        evidence=torch.cat([cross[...,:2],cross[...,8:]],-1).square().mean(-1)
        bias=torch.log1p(evidence/(evidence.mean(-1,keepdim=True)+1.e-6))
        if self.variant=="shifted":
            bias=bias.roll(3,-1)
        logits=self.route(h).squeeze(-1)
        if self.variant!="noenergy":
            logits=logits+bias
        if self.variant=="average":
            logits=logits*0.
        alpha=logits.masked_fill(~valid,-1e4).softmax(-1)*valid
        summary=(h*alpha[...,None]).sum(-2)
        change=1.75*torch.tanh(self.quality(summary).squeeze(-1))
        weight=(torch.log(prior.clamp_min(1.e-12))+change).softmax(-1)
        # Identical action-conditioned signed translation for all variants.
        logits=self.query(events).flatten(2,3)@self.key(h).transpose(-1,-2)*.35355339
        energy=proj.square()
        logits=logits+.5*torch.log1p(energy/(energy.mean(-1,keepdim=True)+1.e-6))
        attention=logits.masked_fill(~valid[:,:,None],-1e4).softmax(-1)
        trust=self.trust(h).squeeze(-1).tanh()
        scale=(12*attention*trust[:,:,None]).clamp(-1.,1.)
        delta=12.*torch.tanh((proj*(1.+scale)).sum(-1).reshape(b,m,n,t)/12.)
        return delta,weight
