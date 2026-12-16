"""A shared seven-action residual on top of 49 GN4 candidates. Physical units mrad."""
import torch
from torch import nn
from torch.nn import functional as F

KINDS=("fork","plain","gru","shift","uniform","static","no_tail","fixed")
WIDTH=16
TIE=.03


class ActionFork(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in KINDS
        self.kind=kind
        self.emb=nn.Linear(24,16)
        self.act=nn.Linear(24,16)
        if kind=="gru":
            self.gru=nn.GRU(16,16,batch_first=True)
        elif kind=="static":
            self.mix=nn.Parameter(torch.eye(12))
        else:
            self.norm=nn.LayerNorm(16)
            self.qkv=nn.Linear(16,48)
            self.out=nn.Linear(16,16)
            self.ff1=nn.Linear(16,32)
            self.ff2=nn.Linear(32,16)
            self.norm2=nn.LayerNorm(16)
        self.key=nn.Linear(16,16)
        self.head=nn.Linear(33,24)
        self.score=nn.Linear(24,1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self,x,bill):
        h=x[:,:288].reshape(-1,12,24)
        q=x[:,288:456].reshape(-1,7,24)
        z=x[:,456:].reshape(-1,7,12)
        mask=h[:,:,6]>0
        a=F.silu(self.act(q))
        h=F.silu(self.emb(h))
        if self.kind=="gru":
            h=self.gru(h)[0]
        elif self.kind=="static":
            h=h+self.mix.softmax(-1)@h
        else:
            u,k,v=self.qkv(self.norm(h)).chunk(3,-1)
            r=(u@k.transpose(1,2))*.25
            h=h+self.out(r.masked_fill(~mask[:,None],-1e4).softmax(-1)@v)
            h=h+self.ff2(F.silu(self.ff1(self.norm2(h))))
        logits=(a@self.key(h).transpose(1,2))*.25
        if self.kind not in ("plain","gru","static","uniform"):
            routed=z.roll(3,-1) if self.kind=="shift" else z
            power=routed.square()
            logits=logits+.5*torch.log1p(power/(power.mean(-1,keepdim=True)+1.e-5))
        if self.kind=="uniform":
            logits=logits*0.
        alpha=logits.masked_fill(~mask[:,None],-1.e4).softmax(-1)*mask[:,None]
        # All heads, including plain Transformer and GRU, have access to
        # exactly the same signed posterior derivative and forward forecasts.
        direction=(z*alpha).sum(-1,keepdim=True)
        joined=torch.cat([a,alpha@h,direction],-1)
        shift=self.score(F.silu(self.head(joined))).squeeze(-1)
        base=torch.log1p(4.*(bill-bill.amin(1,keepdim=True)))
        return base+shift


def choose(value,bill,margin=TIE):
    old=bill.argmin(1)
    new=value.argmin(1)
    gap=value.gather(1,old[:,None]).squeeze(1)-value.amin(1)
    return torch.where(gap>margin,new,old)


def objective(value,truth,kind):
    delta=truth-truth.amin(1,keepdim=True)
    cost=torch.log1p(4.*delta)
    # Remove the unknown common additive score before comparing candidates.
    residual=value-cost
    centered=residual-residual.mean(-1,keepdim=True)
    fit=F.smooth_l1_loss(centered,torch.zeros_like(centered),beta=.4,reduction="none")
    weight=1.+.75*cost.clamp_max(4.) if kind!="no_tail" else torch.ones_like(cost)
    loss=(fit*weight).mean()
    if kind!="no_tail":
        loss=loss+.35*(F.softmax(-value/.6,-1)*delta.clamp_max(20.)).sum(-1).mean()
    return loss
