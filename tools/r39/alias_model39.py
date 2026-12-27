"""Constrained mixtures of persistent load and sign-changing drag. No scoring inputs."""
from base39 import *
import torch as t
from torch import nn
import torch.nn.functional as functional
import alias_features39 as inputs
import alias_flow39 as flow
from alias_data39 import F
from latent_train38 import norm
import joint39 as base
import laws37 as laws

METHODS=("pair","ungated","direct","equal","single","nodiff","constant","temporal")
VISIBLE=("state","source","context","last","observed","goal","signal","contrast")
UNIT=(.08,3.,.08,3.,1.7,.08,.5,.5,.01,100.,.005,.2,.15,3.,9.,3.,
      .5,.4,.4,.5,100.,2.,.01,.09,22.,.17,800.,12.,1.,.02,1.)
FAST=(.002,.12,.004,.32,.08,.01,.16,.16)


def recipe():
    return {**inputs.signed(inputs.__file__,flow.__file__,__file__,base.__file__,laws.__file__),
              **base.servo39.source()}


def files(m,s):
    f=F/"model"/f"{m}_{s}.pt"
    return f,f.with_suffix(".resume"),f.with_suffix(".json")


def features(x):
    return tuple(x[k]for k in VISIBLE)


def take(x,ix):
    return tuple(t0.index_select(0,ix)for t0 in x)


def point_cost(path,goal,w):
    cost=base.metrics(path,goal)
    expected=(cost*w[:,None,:,None]).sum(2)
    return expected,base.changes(expected)


class Model(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in METHODS
        self.kind=kind
        self.register_buffer("units",t.tensor(UNIT))
        self.register_buffer("fast",t.tensor(FAST))
        self.register_buffer("sense",t.tensor((.08,3.,1.7)))
        self.register_buffer("scale",t.tensor((.004,.25,.15,.004,.11,.13,.14,.18,.14,.15)))
        self.register_buffer("price",t.tensor((2.,.07,.035,.07,.035,.07,.035,.07,.035)))
        self.register_buffer("grid",t.tensor((.14,.2,.14,.2)))
        self.register_buffer("resolution",t.tensor(laws.UNIT,dtype=t.float32))
        self.register_buffer("coeff",laws.config((laws.CONTINUE,),"cpu"))
        self.seq=nn.GRU(21,64,batch_first=True)
        self.contextual=nn.Sequential(nn.Linear(256,96),nn.LayerNorm(96),nn.SiLU())
        self.join=nn.Sequential(nn.Linear(64+96+31+31+6,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,112),nn.SiLU())
        self.out=nn.Linear(112,10)
        with t.no_grad():
            self.out.weight.mul_(.08)
            self.out.bias.zero_()
        if kind=="temporal":
            self.memory=nn.GRUCell(14,112)
            self.next=nn.Linear(112,10)
            with t.no_grad():
                self.next.weight.mul_(.05)
                self.next.bias.zero_()

    def revise(self,visible):
        z,prior,h,last,y,goal,wave,evidence=visible
        if self.kind=="direct":
            wave=t.cat((wave[...,:11],t.zeros_like(wave[...,11:20]),wave[...,20:]),-1)
            evidence=t.zeros_like(evidence)
        _,feature=self.seq(wave.contiguous())
        g=t.cat([feature[0],self.contextual(h),z/self.units,(z-prior)/self.units,evidence.asinh()],-1)
        encoded=self.join(g)
        out=self.out(encoded)
        rho=.18*out[:,0].sigmoid()
        precision=evidence[:,0].clamp_min(0.)
        score=evidence[:,1]/(1.+precision).sqrt()
        logit=out[:,1]+score.asinh()
        if self.kind not in ("direct","ungated"):
            logit=logit*(precision/(1.+precision)).sqrt()
        if self.kind=="equal":
            logit=logit*0.
        probability=logit.sigmoid()
        mass=t.stack([probability,1.-probability],1)
        fast=z[:,:8]+self.fast*out[:,2:].tanh()
        return mass,logit,rho,fast,encoded

    def hypotheses(self,z,p,rho,fast):
        # Slow states other than the appended loads have already been estimated from the same causal history.
        def set_load(e,b):
            return t.cat((fast,z[:,8:23],e[:,None],z[:,24:],b[:,None]),-1)
        empty=t.zeros_like(rho)
        e,b=rho*p[:,0],rho*p[:,1]
        if self.kind=="single":
            return set_load(e,b)[:,None],t.ones_like(p[:,:1])
        if self.kind=="constant":
            load=e+b*(fast[:,3]/.04).clamp(-1.,1.)
            return set_load(load,empty)[:,None],t.ones_like(p[:,:1])
        return t.stack([set_load(rho,empty),set_load(empty,rho)],1),p

    def recurrent(self,z,h,last,packet,ref,plans):
        # Same frozen B in this comparator. Its own simulated response supplies a causal nominal sequence.
        n,k,H=plans.shape
        nominal=base.servo39.dyn.solve(z[:,None],last,plans,packet,ref,self.coeff.expand(k,5))[:,:,0]
        current=h.repeat_interleave(k,0)
        seen=packet[:,None].expand(-1,k,-1)
        prev=last[:,None].expand(-1,k)
        memo=t.zeros_like(prev)
        group=t.zeros(n,k,dtype=t.int64,device=h.device)
        row=t.arange(n,device=h.device)[:,None]
        seq=[]
        for j in range(H):
            cmd,memo=laws.action(seen,ref[:,j,None],memo,prev,self.coeff,plans[:,:,j])
            point=nominal[:,:,j,1:]
            x=t.cat((cmd[...,None]/.08,seen/self.sense,point/self.scale),-1)
            current=self.memory(x.flatten(0,1),current)
            correction=self.next(current).view(n,k,10)
            f=point+self.scale*correction.tanh()*3.
            p=t.stack([abs(f[...,5]),abs(f[...,4])],-1)
            upper=t.stack([f[...,6],f[...,8]],-1)
            mean=t.stack([f[...,7],f[...,9]],-1).relu()
            maximum=t.maximum(p,upper)
            grid=t.stack((maximum,t.minimum(mean,maximum.square())),-1).flatten(-2)
            bot=t.cat((f[...,:6],grid,current.view(n,k,-1)),-1)
            same=(group[:,:,None]==group[:,None])&(cmd[:,:,None]==cmd[:,None])
            group=same.to(t.int32).argmax(-1)
            compact=bot[row,group]
            current=compact[...,10:].reshape(n*k,-1).contiguous()
            seen=(compact[...,:3]/self.resolution).round()*self.resolution
            prev=cmd
            seq.append(t.cat((cmd[...,None],compact[...,:10]),-1))
        return t.stack(seq,2)[:,:,None]

    def forward(self,visible,plans):
        z,prior,h,last,y,goal,wave,evidence=visible
        p,logit,rho,fast,feature=self.revise(visible)
        if self.kind=="temporal":
            seq=self.recurrent(z,feature,last,y,goal,plans)
            w=t.ones_like(p[:,:1])
        else:
            state,w=self.hypotheses(z,p,rho,fast)
            seq=flow.branch(state,last,plans,y,goal,self.coeff.expand(plans.size(1),5))
        expected=(seq*w[:,None,:,None,None]).sum(2)
        cost,delta=point_cost(seq,goal,w)
        return p,logit,rho,fast,w,seq,expected,cost,delta


def frozen(visible,plans):
    z,prior,h,last,y,goal,wave,evidence=visible
    seq=base.servo39.dyn.solve(z[:,None],last,plans,y,goal,laws.config((laws.CONTINUE,)*plans.size(1),y.device))
    w=t.ones_like(last[:,None])
    cost,delta=point_cost(seq,goal,w)
    return seq[:,:,0],cost,delta


def interaction(err):
    # Input rows: parent, motion cut, paired mechanism. Never use grouping in the predictor.
    c=err[:,1:]-err[:,:1]
    return norm(c[::2]-c[1::2]).mean()


def loss(net,x,plans,truth,extra,role,unknown,fast_true):
    p,l,rho,fast,w,seq,y,cost,delta=net(x,plans)
    target=t.where(unknown,.5,role)
    likelihood=functional.binary_cross_entropy_with_logits(l,target)
    torque=(rho*p[:,0]-extra*role)
    identity=likelihood+norm((rho-extra)/.035).mean()+.75*(torque/.06).square().mean()
    correct=4.*norm((fast-fast_true)/net.fast).mean()
    errors=(y[...,1:]-truth[...,1:])/net.scale
    residual=norm(errors).mean()+.6*norm(errors[:,1:]-errors[:,:1]).mean()
    # C compares changes within each branch before averaging or pairing mechanisms.
    ideal=base.changes(base.metrics(truth,x[5]))
    offset=(delta-ideal)/net.price
    price=norm(offset[:,1:]).mean()
    cross=interaction(errors)+.3*interaction(offset)
    objective=identity+.55*correct+1.1*residual+.45*price
    if net.kind!="nodiff":
        objective=objective+.25*cross
    with t.no_grad():
        rms=lambda x:x.square().mean(-1).sqrt().mean()
        log=t.stack((objective,likelihood,abs(torque).mean(),abs(rho-extra).mean(),
              (p[:,0]-role).square().mean(),1000.*rms(y[...,4]-truth[...,4]),
              rms(y[...,5]-truth[...,5]),price,cross,correct))
    return objective,log


def fetch(m,s):
    a,_,r=files(m,s)
    assert sha(a)==read(r)["weight"]and read(r)["source"][str(Path(__file__).relative_to(CODE))]==sha(__file__)
    net=Model(m)
    net.load_state_dict(t.load(a,map_location="cpu",weights_only=True))
    return net.cuda().eval()
