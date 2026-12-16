"""GN4-aware residual attention. Candidate fields use only their own effective prefix."""
import torch
from torch import nn
from torch.nn import functional as F
from fork.model import Block

KINDS = ("projected","content","rotate","uniform","gru","static","weights","gain","no_loss")


def pool(x,valid):
    shape = x.shape[:-2]
    x = x.reshape(*shape,12,10,x.shape[-1])
    return (x*valid).sum(-2)/valid.sum(-2).clamp_min(1)


def encode_inputs(f):
    """All physical features are predictions. Units are SI except angle forecasts in mrad."""
    rx = f["rx"]
    ok = (rx[...,4]==0)&(rx[...,3]>=0)
    clean = torch.where(ok[...,None],rx,0.)
    issued = rx[...,0]
    # A measurement contributes exactly once, at its availability time.
    packets = torch.stack([issued*4,clean[...,1]*6,clean[...,2]/8,clean[...,5]*.25,
                           (issued-clean[...,1])*6,clean[...,3]*250,clean[...,6]*2000,
                           clean[...,7]],-1)
    valid = ok.reshape(len(rx),1,12,10,1)
    signals = pool(packets[:,None],valid).expand(-1,4,-1,-1)
    A = torch.where(ok[:,None,:,None,None],f["A"],0.)
    r = torch.where(ok[:,None,:,None],f["innovation"],0.)
    x = .1*A.double().flatten(2,3)
    gram = x.transpose(-1,-2)@x+torch.eye(4,device=x.device)
    inverse = torch.linalg.solve(gram,x.transpose(-1,-2))
    # Signed contribution of each of the 12 ten-ms blocks, in parameter coordinates.
    blocks = -(inverse*r.double().clamp(-6,6).flatten(2)[:,:,None]).reshape(
              len(rx),4,4,12,20).sum(-1).float()
    deriv = .1*(f["B"]-f["B"][:,:,:1])
    # Shape: B x 4 explanations x (49 plans * 20 causal queries) x 12 blocks.
    projection = deriv.flatten(2,3)@blocks
    support = torch.log1p(A.abs().mean(-2))*.2
    features = torch.cat([signals, pool(torch.asinh(r)/4,valid),pool(torch.log1p(r.abs())/4,valid),
                          pool(support,valid),torch.asinh(blocks.transpose(-1,-2)),
                          valid.float().mean(-2).expand(-1,4,-1,-1)],-1)
    # All-clipped and no-measurement histories are distinguishable.
    return (features,f["events"],f["base"],f["weight"],projection)


class TrustFork(nn.Module):
    """Bounded changes to mixture weights and signed increments. No free trajectory decoder."""
    def __init__(self,kind,width=32):
        super().__init__()
        assert kind in KINDS
        self.kind = kind
        self.embed = nn.Linear(21,width)
        self.clock = nn.Parameter(torch.randn(1,12,width)*.025)
        if kind=="gru":
            self.core = nn.GRU(width,width,batch_first=True)
        elif kind=="static":
            self.core = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
            self.mix = nn.Parameter(torch.eye(12))
        else:
            self.core = Block(width)
        self.key = nn.Linear(width,8)
        self.query = nn.Linear(8,8)
        self.quality = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        self.trust = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))
        for head in (self.quality,self.trust):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self,tokens,events,base,prior,proj):
        b,m,plans,t = events.shape[:4]
        valid = tokens[...,20]>0
        h = self.embed(tokens).flatten(0,1)+self.clock
        if self.kind=="gru":
            h = self.core(h)[0]
        elif self.kind=="static":
            h = h+self.mix.softmax(-1)@self.core(h)
        else:
            h = self.core(h,valid.flatten(0,1))
        h = h.reshape(b,m,12,-1)
        summary = (h*valid[...,None]).sum(2)/valid.sum(2,keepdim=True).clamp_min(1)
        change = 1.75*torch.tanh(self.quality(summary).squeeze(-1))
        if self.kind=="gain":
            change = change*0
        weight = (torch.log(prior.clamp_min(1e-12))+change).softmax(-1)
        logits = self.query(events).flatten(2,3)@self.key(h).transpose(-1,-2)*.35355339
        if self.kind in ("projected","rotate","gain","no_loss"):
            # Move ONLY the routing bias in the negative control, not the signed residual.
            relevance = proj.roll(3,-1) if self.kind=="rotate" else proj
            energy = relevance.square()
            logits = logits+.5*torch.log1p(energy/(energy.mean(-1,keepdim=True)+1.e-6))
        if self.kind in ("uniform","weights"):
            logits = logits*0.
        attention = logits.masked_fill(~valid[:,:,None],-1e4).softmax(-1)
        trust = self.trust(h).squeeze(-1).tanh()
        # One token can be discounted or strengthened, never invert the correction.
        adjustment = (12*attention*trust[:,:,None]).clamp(-1.,1.)
        if self.kind=="weights":
            adjustment = adjustment*0.
        response = (proj*(1.+adjustment)).sum(-1).reshape(b,m,plans,t)
        delta = 12.*torch.tanh(response/12.)
        return delta,weight


def costs(base,delta,w,ref):
    q = base+delta.repeat_interleave(10,-1)
    per = ((q-ref[:,None,None]).square().mean(-1)+1.e-6).sqrt()
    return (per*w[:,:,None]).sum(1)


def objective(y,d,w,ref,true,kind):
    forecast = y+d.repeat_interleave(10,-1)
    err = (w[:,:,None,None]*forecast).sum(1)-true
    diff = err[:,1:]-err[:,:1]
    term = (err.square().mean(-1)+.01).sqrt().mean()+1.5*(diff.square().mean(-1)+.01).sqrt().mean()
    actual = ((true-ref[:,None]).square().mean(-1)+1e-6).sqrt()
    predicted = costs(y,d,w,ref)
    value = (F.softmax(-predicted/1.25,-1)*(actual-actual.amin(1,keepdim=True))).sum(1)
    centered = (predicted-actual)-(predicted-actual).mean(-1,keepdim=True)
    criterion = torch.log1p(value).mean()+.2*(centered.square()+1.).sqrt().mean()
    return term+(0. if kind=="no_loss" else 1.)*criterion
