"""Residual routing that separates shared dynamics, relative response and choice."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from fork.model import Block,clean

VARIANTS = ("aligned","plain","old_prior","relative","permuted","signed","no_decision",
            "fixed_weights","uniform_read","gru","static","mean_choice")


def projection(A,B,innovation,kind):
    # Same anchor inside each hypothesis, known before considering other plans.
    # Frozen G0 tape is causal. B is sampled on the first tick of each 10 ms bin.
    b,m,j,t,_ = B.shape
    signed = B.new_zeros(b,m,j,t)
    key = kind if kind in ("old_prior","relative","permuted","plain") else "aligned"
    if key=="plain":
        return A.new_zeros(b,m,j,t,A.shape[2]), signed
    delta = B if key=="old_prior" else B-B[:,:,:1]
    u = delta.flatten(2,3)
    if key in ("old_prior","relative"):
        a = F.normalize(A.flatten(-2),dim=-1,eps=1e-6).reshape_as(A)
        direction = F.normalize(u,dim=-1,eps=1e-6)
        c = (direction@a.flatten(2,3).transpose(-1,-2)).reshape(b,m,j,t,-1,2).square().sum(-1)
        return .45*torch.log(1e-6+c),signed
    # Directional influence of a whitened past measurement on the predicted
    # difference. Work in four dimensionless coordinates with 10% prior scale.
    X = A.flatten(2,3).double()*.1
    L = torch.linalg.solve(X.transpose(-1,-2)@X+torch.eye(4,device=X.device),
                           X.transpose(-1,-2)).float()
    if key=="permuted":
        u = u.roll(1,-1)
    influence = .1*u@L
    signed = -(influence@innovation.clamp(-6,6).flatten(2)[...,None]).reshape(b,m,j,t)
    score = influence.reshape(b,m,j,t,-1,2).square().sum(-1)
    # Normalize WITHIN a query. A fixed 1 mrad^2 null mass overwhelms almost
    # every direction; retain a learned null content instead. A zero direction
    # recovers ordinary content attention. No future label sets this scale.
    relative = score/(score.mean(-1,keepdim=True)+1.e-12)
    bias = .65*torch.log1p(relative)
    return bias, 12*torch.tanh(signed/12.)


def build(data,kind):
    rx,_,s,prior,r,A,B,events,base = data
    mask = (rx[...,4]==0)&(rx[...,3]>=0)
    r = torch.where(mask[:,None,:,None],r,torch.zeros_like(r))
    A = torch.where(mask[:,None,:,None,None],A,torch.zeros_like(A))
    bias,signed = [],[]
    for i in range(0,len(s),64):
        k = slice(i,i+64)
        u,v = projection(A[k],B[k],r[k],kind)
        bias.append(u.half())
        signed.append(v)
    return rx,s,prior,r,events,base,torch.cat(bias),torch.cat(signed)


class Router(nn.Module):
    def __init__(self,kind,dim=48):
        super().__init__()
        assert kind in VARIANTS
        self.kind = kind
        self.embed = nn.Linear(12,dim)
        self.position = nn.Parameter(.025*torch.randn(1,120,dim))
        if kind=="gru":
            self.encoder = nn.GRU(dim,dim,batch_first=True)
        elif kind=="static":
            self.fixed = nn.Parameter(torch.zeros(4,120))
            self.encoder = nn.Linear(4*dim,dim)
        else:
            self.encoder = nn.ModuleList([Block(dim) for _ in range(2)])
        self.state = nn.Sequential(nn.Linear(19,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.innov = nn.Sequential(nn.Linear(2,dim),nn.Tanh())
        self.kv = nn.Linear(dim,32)
        self.evidence = nn.Linear(dim,dim)
        self.id = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim),nn.SiLU())
        self.mix = nn.Linear(dim,1)
        self.offset = nn.Linear(dim,3)
        self.q = nn.Linear(8,16)
        self.ctx = nn.Linear(dim,16)
        self.effects = nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))
        self.gate = nn.Linear(8,4)
        self.null = nn.Parameter(torch.zeros(1))
        self.strength = nn.Parameter(torch.tensor(0.))
        self.register_buffer("grid",torch.arange(120,dtype=torch.float32))
        t = torch.arange(1,201,dtype=torch.float32)
        dt = (t[None]-10*torch.arange(20)[:,None]).clamp_min(0)*.001
        def impulse(t):
            return 1000*(1-torch.exp(-42*t)*(1+42*t))/(.006*42**2)
        self.register_buffer("response",impulse(dt)-impulse((dt-.01).clamp_min(0)))
        self.register_buffer("initial",torch.stack((torch.exp(-t/60),t*.02*torch.exp(-t/80),
                                                  1.-torch.exp(-t/90))))
        nn.init.zeros_(self.offset.bias)
        nn.init.normal_(self.offset.weight,std=.01)
        nn.init.normal_(self.effects[-1].weight,std=.01)
        nn.init.zeros_(self.effects[-1].bias)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self,rx,state,score,innovation,events,base,bias,signed):
        x,ok = clean(rx)
        tok = self.embed(x)+self.position
        if self.kind=="gru":
            tok = self.encoder(tok)[0]
            pooled = tok[:,-1]
        elif self.kind=="static":
            pooled = self.encoder((self.fixed.softmax(-1)@tok).flatten(1))
        else:
            for layer in self.encoder:
                tok = layer(tok,ok)
            pooled = (tok*ok[...,None]).sum(1)/ok.sum(1,keepdim=True).clamp_min(1)
        # The residual, not privileged mechanism identity, distinguishes worlds.
        valid = ok[:,None,:,None]
        mem = self.innov(torch.asinh(torch.where(valid,innovation,0.))*.25)
        joint = (mem*valid).sum(2)/valid.sum(2).clamp_min(1)
        z = self.id(self.evidence(pooled)[:,None]+self.state(state)+joint)
        offset = 22.*self.offset(z).tanh()@self.initial
        prior = -torch.log1p(10*score)
        adj = 2.5*torch.tanh(self.mix(z).squeeze(-1))
        w = (prior+(0. if self.kind=="fixed_weights" else adj)).softmax(-1)
        k,v = self.kv(tok[:,None]+mem).chunk(2,-1)
        query = self.q(events)
        logits = query.flatten(2,3)@k.transpose(-1,-2)*.25
        if self.kind=="uniform_read":
            logits = logits*0
        else:
            logits = logits+bias.flatten(2,3).float()
        logits = logits.masked_fill(~ok[:,None,None,:],-1e4)
        attn = torch.cat((logits,self.null.expand_as(logits[...,:1])),-1).softmax(-1)[...,:-1]
        read = (attn@v).reshape_as(query)
        feature = torch.cat([F.silu(query+self.ctx(z)[:,:,None,None]),read],-1)
        expert = self.effects(feature)
        rho = (expert*self.gate(events).softmax(-1)).sum(-1)
        corr = (.45*rho.tanh())@self.response
        if self.kind=="signed":
            corr = corr+self.strength.tanh()*signed.repeat_interleave(10,dim=-1)
        # Difference correction shares the same functional; offset enters once.
        worlds = base+offset[:,:,None]+(corr-corr[:,:,:1])
        y = (worlds*w[:,:,None,None]).sum(1)
        return y,worlds,w


def costs(result,ref,kind):
    y,worlds,w = result
    if kind=="mean_choice":
        return ((y-ref[:,None]).square().mean(-1)+1e-5).sqrt()
    local = ((worlds-ref[:,None,None]).square().mean(-1)+1e-5).sqrt()
    return (local*w[:,:,None]).sum(1)


def objective(result,truth,ref,kind):
    e = result[0]-truth
    d = e[:,1:]-e[:,:1]
    position = (e.square().mean(-1)+.01).sqrt().mean()
    effect = (d.square().mean(-1)+.01).sqrt().mean()
    j = costs(result,ref,kind)
    target = ((truth-ref[:,None]).square().mean(-1)+1e-5).sqrt()
    gap_err = j-target
    centered = gap_err-gap_err.mean(-1,keepdim=True)
    expected = (F.softmax(-j/1.5,-1)*(target-target.amin(-1,keepdim=True))).sum(-1)
    decision = ((centered.square()+1).sqrt()-1).mean()+expected.mean()
    return position+1.5*effect+(0. if kind=="no_decision" else .35)*decision
