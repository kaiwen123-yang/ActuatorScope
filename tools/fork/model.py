"""Trainable history readout over shared, autonomous mechanism forecasts."""
import math

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("fork","transformer","static","mlp","gru","ssm","naid","features80",
            "features91","no_time","no_id","no_fork","no_expert","no_innovation",
            "no_radii","no_bias","shuffle","physical_only","no_delta","short",
            "common","event_only","no_time_source","single","naid_full")


class Graph(nn.Module):
    """Exchange aligned evidence at one decision. Edges are upstream relations."""
    def __init__(self, width, mode="chain"):
        super().__init__()
        self.mix = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width,width,bias=False)
        self.mode = mode

    def forward(self, x, coupling):
        if self.mode=="independent" or x.shape[1]==1:
            return x
        q,k,v = self.mix(x).chunk(3,-1)
        i = torch.arange(x.shape[1],device=x.device)
        if self.mode=="shuffle":
            i = torch.tensor([0,2,4,1,5,3],device=x.device)
        allowed = abs(i[:,None]-i[None])<=1
        logits = q@k.transpose(-1,-2)/math.sqrt(x.shape[-1])+coupling
        if self.mode!="dense":
            logits = logits.masked_fill(~allowed,-1e4)
        return x+self.out(logits.softmax(-1)@v)


class Block(nn.Module):
    def __init__(self, width, gated=False):
        super().__init__()
        self.gated = gated
        self.pre = nn.LayerNorm(width)
        self.proj = nn.Linear(width,(4 if gated else 3)*width)
        self.out = nn.Linear(width,width)
        self.ff = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                                nn.GELU(),nn.Linear(2*width,width))

    def forward(self, x, valid):
        b,t,d = x.shape
        q,k,v,*gate = self.proj(self.pre(x)).chunk(4 if self.gated else 3,dim=-1)
        split = lambda a:a.reshape(b,t,4,d//4).transpose(1,2)
        y = F.scaled_dot_product_attention(split(q),split(k),split(v),
                                            attn_mask=valid[:,None,None,:])
        y = y.transpose(1,2).reshape(b,t,d)
        if self.gated:
            y = y*gate[0].sigmoid()
        x = x+self.out(y)
        return x+self.ff(x)


def clean(rx):
    # Duplicate readings are ignored. Previously sent commands remain available.
    valid = (rx[...,4]==0) & (rx[...,3]>=0)
    raw = torch.where(valid[...,None],rx,torch.zeros_like(rx))
    u = rx[...,0]
    a,v,age,_,i,quant,known = raw[...,1:].unbind(-1)
    k = torch.arange(u.shape[1],device=u.device,dtype=rx.dtype)
    seen = torch.where(valid,k,-1000.).cummax(1).values
    dt = (k-F.pad(seen[:,:-1],(1,0),value=-1000.)).clamp(1,16)
    return torch.stack([u*5,a*8,v/8,i/4,(u-a)*6,(u-F.pad(u[:,:-1],(1,0)))*10,
                        1-valid.float(),dt/8,age*250,known,quant*2000,
                        (k-1000*age)/120],-1), valid


class ForkFormer(nn.Module):
    """Common physics in all variants. Positions in mrad, residual torque in N m."""
    def __init__(self, variant="fork", width=48, joint_graph="independent"):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.width = d = 192 if variant=="naid_full" else width
        self.event_time = variant!="no_time"
        self.id_tokens = variant!="no_id"
        self.fork_head = variant!="no_fork"
        self.experts = variant!="no_expert"
        self.innovation = variant!="no_innovation"
        self.radii = variant!="no_radii"
        self.beta = .45 if variant in ("fork","no_time","no_id","no_fork","no_expert",
                "no_innovation","no_radii","shuffle","physical_only","no_delta","short",
                "common","no_time_source","single") else 0.
        self.graph = Graph(d,joint_graph) if joint_graph!="independent" else None
        self.embed = nn.Linear(12,d)
        self.pos = nn.Parameter(.02*torch.randn(1,120,d))
        if variant=="static":
            self.mix = nn.Parameter(torch.zeros(4,120))
            self.pool = nn.Linear(4*d,d)
        elif variant=="mlp":
            self.mlp = nn.Sequential(nn.Linear(120*12,d),nn.SiLU(),nn.Linear(d,d))
        elif variant=="gru":
            self.gru = nn.GRU(d,d,batch_first=True)
        elif variant=="ssm":
            self.decay = nn.Parameter(torch.linspace(-2.,6.,d))
            self.read = nn.Linear(d,d)
        elif variant in ("features80","features91"):
            if variant=="features91":
                self.encoder = nn.Sequential(nn.Linear(120*12,32),nn.SiLU(),nn.Linear(32,11))
            self.old = nn.Sequential(nn.Linear(80 if variant=="features80" else 91,96),
                                     nn.SiLU(),nn.Linear(96,d))
        else:
            self.layers = nn.ModuleList(Block(d, variant.startswith("naid"))
                                        for _ in range(4 if variant.startswith("naid") else 2))
        self.idq = nn.Parameter(torch.randn(3,d)*.15)
        self.id_read = nn.Linear(3*d,d)
        self.state = nn.Linear(19,d)
        self.update = nn.Linear(2,d,bias=False)
        self.root = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU())
        self.weight = nn.Linear(d,1)
        self.initial = nn.Linear(d,2)
        self.common = nn.Linear(d,2,bias=False)
        self.key = nn.Linear(d,16)
        self.value = nn.Linear(d,16)
        self.query = nn.Linear(8,16)
        self.bias = nn.Linear(d,16)
        self.expert = nn.Linear(16,4)
        self.router = nn.Linear(8,4)
        self.single = nn.Linear(16,1)
        self.scale = nn.Linear(16,2)
        # Green function of a damped second-order nominal residual channel.
        # The 10 ms torque is sampled at the start of each bin, then held.
        t = torch.arange(1,201,dtype=torch.float32)
        dt = (t[None]-torch.arange(20)[:,None]*10).clamp_min(0)*.001
        def step(x):
            return 1000*(1-torch.exp(-42*x)*(1+42*x))/(.006*42**2)
        self.register_buffer("kernel",step(dt)-step((dt-.01).clamp_min(0)))
        self.register_buffer("basis",torch.stack([torch.exp(-t/80),t*.02*torch.exp(-t/80)]))
        self.register_buffer("clock",torch.arange(120,dtype=torch.float32))

    def encode(self, rx, f80, coupling=None):
        x, ok = clean(rx)
        if self.variant=="short":
            ok = ok & (self.clock>=110)
            x = torch.where((self.clock>=110)[None,:,None],x,torch.zeros_like(x))
        if not self.event_time:
            x = torch.cat([x[...,:7],torch.zeros_like(x[...,7:])],-1)
        if self.variant=="no_time_source":
            x = torch.cat([x[...,:8],x[...,8:10]*0,x[...,10:11],
                           self.clock.expand_as(x[...,0])[...,None]/120],-1)
        t = self.embed(x)+self.pos
        # Keep sent-command tokens separate from valid measurement evidence.
        if self.variant=="static":
            z = self.pool((self.mix.softmax(-1)@t).flatten(1))
        elif self.variant=="mlp":
            z = self.mlp(x.flatten(1))
        elif self.variant=="gru":
            z = self.gru(t)[1][0]
        elif self.variant=="ssm":
            decay = self.decay.sigmoid().clamp_min(.001)
            weights = (1-decay)*decay**(119-self.clock[:,None])
            z = self.read((t*weights).sum(1))
        elif self.variant.startswith("features"):
            inputs = f80 if self.variant=="features80" else torch.cat([self.encoder(x.flatten(1)),f80],1)
            z = self.old(inputs)
            t = z[:,None,:].expand_as(t)
        else:
            # All elements of this window strictly precede the forecast.
            # Rebuild the encoded sequence when a new packet arrives.
            for layer in self.layers:
                t = layer(t,ok)
            if self.id_tokens and not self.variant.startswith("naid") and self.variant!="transformer":
                logits = (self.idq@t.transpose(1,2))/math.sqrt(self.width)
                z = self.id_read((logits.masked_fill(~ok[:,None],-1e4).softmax(-1)@t).flatten(1))
            else:
                z = (t*ok[...,None]).sum(1)/ok.sum(1,keepdim=True).clamp_min(1)
        if self.graph is not None and coupling is not None:
            z = self.graph(z.reshape(len(coupling),-1,self.width),coupling).reshape(-1,self.width)
        return z,t,ok

    def forward(self,rx,f80,state,prior,innovation,A,B,events,base,coupling=None):
        z,t,ok = self.encode(rx,f80,coupling)
        m = state.shape[1]
        h = self.root(z[:,None]+self.state(state))
        innov = torch.where(ok[:,None,:,None],innovation,torch.zeros_like(innovation))
        # No future telemetry, including for the shared innovation.
        residual = self.update(torch.asinh(innov)*.25) if self.innovation else torch.zeros_like(h[:,:,None])
        context = residual.sum(2)/ok.sum(1)[:,None,None].clamp_min(1)
        logits = self.weight(h).squeeze(-1)-torch.log1p(prior*10)
        weights = logits.softmax(-1)
        if self.variant=="single":
            weights = torch.cat([torch.ones_like(weights[:,:1]),torch.zeros_like(weights[:,1:])],1)
        mem = t[:,None]+(0. if self.variant=="common" else residual)
        k,v = self.key(mem), self.value(mem)
        q = self.query(events)
        logits = (q.flatten(2,3)@k.transpose(-2,-1))*.25
        if self.variant=="physical_only":
            logits = logits*0
        if self.beta:
            # A[B,M,T,S,P], B[B,M,J,Q,P]. Same four normalized axes.
            a = torch.where(ok[:,None,:,None,None],A,torch.zeros_like(A))
            a = F.normalize(a.flatten(-2),dim=-1,eps=1e-6).reshape_as(A)
            b = F.normalize(B.flatten(2,3),dim=-1,eps=1e-6)
            if self.variant=="shuffle":
                b = b.roll(1,-1)
            c = (b@a.flatten(2,3).transpose(-1,-2)).reshape(*logits.shape,2).square().sum(-1)
            logits = logits+self.beta*torch.log(1e-6+c)
        logits = logits.masked_fill(~ok[:,None,None],-1e4)
        # Null key with exactly zero value for an uninformative history.
        attention = F.pad(logits,(0,1)).softmax(-1)[...,:-1]
        read = (attention@v).reshape_as(q)
        if self.variant=="event_only":
            read = read*0
        feat = F.silu(q+read+self.bias(h)[:,:,None,None,:])
        if self.experts:
            rho = (self.expert(feat)*self.router(events).softmax(-1)).sum(-1)
        else:
            rho = self.single(feat).squeeze(-1)
        # Only a bounded correction enters the linearized residual dynamics.
        shift = .45*rho.tanh()@self.kernel
        phi = base+shift
        common = 25*self.common(context).tanh()@self.basis
        if self.fork_head:
            anchor = base[:,:,:1]+(30*self.initial(h).tanh()@self.basis)[:,:,None]
            per = anchor+common[:,:,None]+(phi-phi[:,:,:1])
        else:
            per = phi+common[:,:,None]
        y = (per*weights[:,:,None,None]).sum(1)
        radii = F.softplus(self.scale(feat.mean(3)))+.02
        scales = (radii*weights[:,:,None,None]).sum(1)
        if not self.radii:
            scales = torch.ones_like(scales)
        return y, scales[:,0,0], scales[:,1:,1], weights


def loss(model, predictions, labels):
    y,ra,rd,_ = predictions
    err = y-labels
    delta = err[:,1:]-err[:,:1]
    a = (err[:,0].square().mean(-1)+1e-6).sqrt()
    d = (delta.square().mean(-1)+1e-6).sqrt()
    val = (err.square().mean(-1)+1e-6).sqrt().mean()
    if model.variant!="no_delta":
        val = val+d.mean()*1.5
    if model.radii:
        target = torch.cat((a[:,None],d),1).detach().clamp_min(.02)
        pred = torch.cat((ra[:,None],rd),1)
        val = val+.25*F.smooth_l1_loss(pred.log(),target.log())
    return val
