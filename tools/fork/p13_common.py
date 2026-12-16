"""Action-specific corrections shared by the four hypotheses in one menu."""
import torch
from torch import nn
from fork.p13_model import TrustFork

KINDS=("bridge","plain","misaligned","unweighted","rnn","fixed","anchor")


class CommonFork(TrustFork):
    def __init__(self,name,width=32):
        assert name in KINDS
        parent=dict(plain="content",misaligned="rotate",unweighted="uniform",
                    rnn="gru",fixed="static").get(name,"projected")
        super().__init__(parent,width)
        self.variant=name
        self.value=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,8))
        self.translate=nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.translate[-1].weight)
        nn.init.zeros_(self.translate[-1].bias)
        self.register_buffer("ramp",(torch.arange(20)/4.).clamp_max(1.))

    def forward(self,tokens,events,base,prior,proj):
        b,m,n,t=events.shape[:4]
        valid=tokens[...,20]>0
        h=self.embed(tokens).flatten(0,1)+self.clock
        if self.kind=="gru":
            h=self.core(h)[0]
        elif self.kind=="static":
            h=h+self.mix.softmax(-1)@self.core(h)
        else:
            h=self.core(h,valid.flatten(0,1))
        h=h.reshape(b,m,12,-1)
        summary=(h*valid[...,None]).sum(2)/valid.sum(2,keepdim=True).clamp_min(1)
        weight=(torch.log(prior.clamp_min(1e-12))+1.75*torch.tanh(
                    self.quality(summary).squeeze(-1))).softmax(-1)
        query=self.query(events).flatten(2,3)
        logits=query@self.key(h).transpose(-1,-2)*.35355339
        # Factorial comparison. rnn/fixed retain the same physical query bias.
        if self.kind!="content":
            energy=(proj.roll(3,-1) if self.kind=="rotate" else proj).square()
            logits=logits+.5*torch.log1p(energy/(energy.mean(-1,keepdim=True)+1.e-6))
        if self.kind=="uniform":
            logits=logits*0.
        att=logits.masked_fill(~valid[:,:,None],-1e4).softmax(-1)*valid[:,:,None]
        trust=self.trust(h).squeeze(-1).tanh()
        scale=(12*att*trust[:,:,None]).clamp(-1.,1.)
        signed=12.*torch.tanh((proj*(1.+scale)).sum(-1).reshape(b,m,n,t)/12.)
        # Unlike a mixture-only head, the shared adjustment may move all four
        # trajectories in the same direction. No other candidate is queried.
        evidence=att@self.value(h)
        offset=self.translate(torch.cat((evidence,query),-1)).reshape(b,m,n,t)
        offset=24.*torch.tanh(offset.mean(1,keepdim=True))*self.ramp
        if self.variant=="anchor":
            offset=offset*0.
        return signed+offset,weight
