"""Finite electromechanical response model in synchronized command coordinates.
Time-series readout is strictly causal in proposed moves. Price uses the complete proposed future.
No simulation truth as network input. All time series use interval-start packet conventions.
"""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

VARIANTS=("paired","single","direct","nofee","unpaired","short")
def linear(in_dim,width,out_dim):return nn.Sequential(nn.Linear(in_dim,width),nn.SiLU(),nn.Linear(width,out_dim))
def order(z):return z.flatten(0,1)
def squared(v):
    # [batch, action, time, column], squared at this point; 21 out of 26 slide intervals remain.
    return torch.cat((v[...,0].sum(-1,keepdim=True),v[...,:21,0].sum(-1,keepdim=True),
                v[...,1:3].sum((-1,-2))[...,None],v[...,:21,1:3].sum((-1,-2))[...,None],v[...,3:].sum(-2)),-1)
def physical(level,delta,prefix,past,span=None):
    x=level[:,None,:,15:30];d=delta[...,15:30]
    H=prefix[:,None]+squared(x*x)
    D=squared(d*(2.*x+d))
    if span is None:span=H.new_tensor([64.,26.,64.,26.]+[64.]*12)
    R=(H/span).clamp_min(1.e-18).sqrt()
    R1=((H+D)/span).clamp_min(1.e-18).sqrt()
    dr=D/(span*(R1+R))
    a=level[:,None,:,30:43]
    peak=torch.maximum(past[:,None],a.amax(2));b=a+delta[...,30:43]
    dp=torch.maximum(past[:,None],b.amax(2))-peak
    release=a[:,:,33:,0].amax(-1,keepdim=True).clamp_min(0.)
    rel=b[:,:,33:,0].amax(-1,keepdim=True).clamp_min(0.)-release
    def combine(r,p,f):return torch.cat([r[...,:4],p[...,:1],f,r[...,4:],p[...,1:]],-1)
    return combine(R,peak,release),combine(dr,dp,rel)
def rhs(mat,wire):
    # [b,*dims,48] times [b,a,48]
    return torch.bmm(wire,mat.flatten(1,-2).transpose(-1,-2)).reshape(wire.shape[0],wire.shape[1],*mat.shape[1:-1])
class Twin(nn.Module):
    def __init__(self,method,scales):
        super().__init__();assert method in VARIANTS
        self.method=method
        for k,v in scales.items():self.register_buffer("n_"+k,torch.as_tensor(v).float())
        self.register_buffer("span",torch.tensor([64.,26.,64.,26.]+[64.]*12))
        self.encoder=linear(178,128,96)
        self.history=nn.GRU(96,96,batch_first=True)
        self.state=linear(192,96,13)
        self.bridge=linear(109,112,96)
        self.future=nn.GRU(122,96,batch_first=True)
        self.base=linear(96,96,61)
        self.drive=linear(157,112,80)
        self.motion=nn.GRU(80,80,batch_first=True)
        self.signal=linear(160,112,61)
        self.pricing=linear(30*3+80+96,160,128)
        self.readout=nn.Linear(128,30*4)
    def context(self,hist,base,learn):
        y=((hist-self.n_h0)/self.n_h1).clamp(-10.,10.)
        if self.method=="short":
            y=torch.cat([y[:,:-4]*0.,y[:,-4:]],1)
        stem=self.encoder(y)
        mem=self.history(stem)[0]
        state=self.state(torch.cat([stem,mem],-1))
        now=hist[...,53:66]+state*self.n_s
        start=self.bridge(torch.cat([mem[:,-1],state[:,-1]],-1))[None].contiguous()
        inp=torch.cat([((base-self.n_b0)/self.n_b1).clamp(-10.,10.),((learn-base)/self.n_r).clamp(-10.,10.)],-1)
        c=self.future(inp,start)[0]
        level=learn+self.base(c)*self.n_l
        return now,c,level
    def advance(self,c,lin):
        # Append the no-action branch, then subtract its hidden drift even for the direct network.
        n,m,t,f=lin.shape
        args=torch.cat([lin,torch.zeros_like(lin[:,:1])],1)/self.n_e
        x=torch.cat([args.clamp(-12.,12.),c[:,None].expand(-1,m+1,-1,-1)],-1)
        v=self.drive(x);w=self.motion(v.flatten(0,1))[0].reshape(n,m+1,t,-1)
        a=self.signal(torch.cat([v,w],-1))
        effect=(a[:,:m]-a[:,m:])*self.n_e
        # A reading at the start of t is determined by issued commands strictly before t.
        meter=F.pad(effect[:,:,:-1,49:],(0,0,1,0))
        if self.method!="direct":
            effect=torch.cat([effect[:,:,:,:49]+lin[:,:,:,:49],meter+lin[:,:,:,49:]],-1)
        else:effect=torch.cat([effect[:,:,:,:49],meter],-1)
        return effect,w[:,:m,-1]-w[:,m:,-1]
    def forward(self,hist,base,learn,past,prefix,kernel,gradient,physical_grad,wire):
        now,c,level=self.context(hist,base,learn)
        lin=rhs(kernel,wire)
        delta,state=self.advance(c,lin)
        nominal,power=physical(level,delta,prefix,past,self.span)
        slope=rhs(gradient,wire);prior=rhs(physical_grad,wire)
        f=torch.cat([power,slope,prior],-1)/self.n_p.repeat(3)
        v=self.pricing(torch.cat([torch.asinh(f),state,c[:,-1:, :].expand(-1,wire.shape[1],-1)],-1))
        raw=self.readout(v).reshape(*wire.shape[:2],30,4)
        # Continuous zero correction and deterministic zero risk when the entire move is zero.
        norm=(wire.square().sum(-1,keepdim=True)/4.e-8)
        size=norm/(1.+norm)
        fee=power
        if self.method!="nofee":
            fee=power+size*raw[...,0]*self.n_p
            if self.method=="direct":fee=size*raw[...,0]*self.n_p
        sigma=self.n_p*(.025+F.softplus(raw[...,1]))
        alarm=raw[...,2:]
        return dict(current=now,level=level,effect=delta,fee=fee,sigma=sigma,logits=alarm,
                    probability=alarm.sigmoid()*(norm>0.)[...,None],base_cost=nominal,power=power,slope=slope)
    def loss(self,d,idx,which):
        # Select the same mechanism/action contrasts for all training variants.
        names=("hist","base","learn","past","prefix","kernel","gradient","physical")
        subset=[order(d[k].index_select(0,idx)) for k in names]
        v=d["wire"][idx[:,None],which]
        a=v[:,None].expand(-1,2,-1,-1).flatten(0,1)
        pred=self(*subset,a)
        def mean(x):return (x.square()+.01).sqrt().mean()
        def truth(k):
            x=d[k]
            return order(x[idx[:,None],:,which].transpose(1,2))
        E=(pred["effect"]-truth("effect"))/self.n_e
        delta=(pred["fee"]-truth("fee"))/self.n_p
        risk=truth("risk")
        frac=(pred["sigma"]/self.n_p)
        likelihood=(frac.log()+.5*(delta/frac).square()).mean()
        bce=F.binary_cross_entropy_with_logits(pred["logits"],risk,reduction="none")
        typ=bce[...,0].mean()+.5*(bce[...,1]*(1.+12.*risk[...,1])).mean()
        cur=(pred["current"]-order(d["current"].index_select(0,idx)))/self.n_s
        base=(pred["level"]-order(d["level"].index_select(0,idx)))/self.n_l
        lstate=mean(cur)+.5*mean(cur[:,-1:])+.6*mean(cur[...,0])
        path=mean(E)+.25*mean(E[...,0])+.2*mean(E[...,9])
        scalar=mean(delta)+.3*mean(delta[...,:2])+.12*mean(delta[...,12])
        cross=mean(E[1::2]-E[::2])+.6*mean(delta[1::2]-delta[::2])
        cost=path+.47*lstate+.45*mean(base)+.45*scalar+.09*typ+.012*likelihood
        if self.method not in ("single","unpaired"):cost=cost+.24*cross
        if self.method!="unpaired":cost=cost+.08*mean(cur[1::2]-cur[::2])
        return cost,torch.stack([cost,lstate,mean(base),path,scalar,cross,typ,likelihood])
def tensor(d,dev):
    return {k:torch.as_tensor(v,dtype=torch.float32,device=dev)for k,v in d.items()}
def target(d):
    return [d[k]for k in ("hist","base","learn","past","prefix","kernel","gradient","physical")]
