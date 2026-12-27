"""Carry two intervened electromechanical states. The only real inputs are actual command and message histories."""
from base39 import *
import torch as t
from torch import nn
from torch.nn import functional as fun
import alias_model39 as prev
import step_layer39 as flow
from contrast39 import ROOT
import laws37 as law

METHODS=("inside","outside","mixed","individual","nodiff","direct","reset","short","static","outside_mix","gru","single")
NO_CONDITIONAL=("mixed","outside_mix","gru","single")
PS=("state","source","context","last","observed","goal","signal","contrast")
assert PS==prev.VISIBLE
OUTS=("outside","outside_mix","gru")


def source():
    return {**prev.recipe(),**signed(__file__,flow.__file__,law.__file__)}


def files(name,s):
    f=ROOT/"model"/f"{name}_{s}.pt"
    return f,f.with_suffix(".resume"),f.with_suffix(".json")


def pack(a,b):
    # Per parent, a is (two actual histories at 160); b is their two observed 8-step continuations.
    x=a.reshape(-1,1,2,*a.shape[1:])
    y=b.reshape(-1,2,2,*b.shape[1:])
    return t.cat((x,y),1).flatten(0,2)


def take(v,first):
    a=v.reshape(-1,3,2,*v.shape[1:])
    return (a[:,:1] if first else a[:,1:]).flatten(0,2)


def copies(v):
    return v.reshape(-1,1,2,*v.shape[1:]).expand(-1,2,-1,*([-1]*(v.ndim-1))).flatten(0,2)


def columns(x):
    return tuple(x[k]for k in PS)


class Branch(prev.Model):
    def __init__(self,name):
        if name not in METHODS:
            raise ValueError(name)
        super().__init__("temporal")
        self.method=name
        self.kind=name if name in ("direct","single")else "pair"
        self.bridge=nn.Sequential(nn.Linear(235,64),nn.SiLU(),nn.Linear(64,9))
        with t.no_grad():
            self.bridge[-1].weight.mul_(.1)
            self.bridge[-1].bias.fill_(-1.5)
        self.register_buffer("spread",t.tensor([.24,.32,.18,.30,.26]))
        self.register_buffer("send_scale",t.tensor([.08,.03,.08,.08,3.,1.7,.08,3.,.01,1.,1.]))

    def infer(self,x):
        p,l,rho,fast,feature=self.revise(x)
        if self.method=="gru":
            z=t.cat([x[0],x[0].new_zeros(len(p),1)],-1)[:,None]
            mass=t.ones_like(p[:,:1])
        else:
            z,mass=self.hypotheses(x[0],p,rho,fast)
        h=feature[:,None].expand(-1,z.size(1),-1).contiguous()
        return z,h,mass,p,l,rho,fast

    def update_coefficients(self,z,cmd,old,seen,hidden):
        # Coordinates: a,v,q,w,i,r,z,h, then mechanical constants, torque, drive and extra drag.
        features=t.stack((cmd,cmd-old,cmd-z[...,5],z[...,5]-z[...,0],z[...,1],z[...,4],
                  z[...,2],z[...,3],z[...,0]-z[...,2],z[...,6],z[...,7]),-1)
        # Fourteen inputs. The estimated motor and load angle plus their difference replace a direct law label.
        raw=t.cat((features/self.send_scale,seen/self.sense),-1)
        nh=self.memory(raw.reshape(-1,14),hidden.reshape(-1,112))
        effect=self.next(nh).tanh().view(*cmd.shape,10)
        # Bounded, per-frame departure from the same base coefficients. No cumulative parameter walk.
        tx=(z[...,14:15]+.90*effect[...,0:1]).clamp(0.,19.)
        limit=z[...,21:22]*t.exp(.25*effect[...,1:2])
        drag=z[...,22:23]*t.exp(.42*effect[...,2:3])
        gain=z[...,24:29]*t.exp(self.spread*effect[...,3:8])
        band=(z[...,29:30]+.012*effect[...,8:9]).clamp(0.,.10)
        shape=(z[...,30:31]+.26*effect[...,9:10]).clamp(0.,1.)
        zz=t.cat((z[...,:14],tx,z[...,15:21],limit,drag,z[...,23:24],gain,band,shape,z[...,31:]),-1)
        return zz,nh.view_as(hidden)

    def frame(self,z,h,prev,seen,cmd):
        assert z.shape[:-1]==h.shape[:-1]==cmd.shape==prev.shape
        assert z.size(-1)==32 and h.size(-1)==112
        if self.method=="static"or self.method in OUTS:
            drive=z
        else:
            drive,h=self.update_coefficients(z,cmd,prev,seen,h)
        value=flow.step(drive,prev,cmd)
        current=value[...,:11]
        state=t.cat((value[...,11:],z[...,8:]),-1)
        if self.method in OUTS:
            point=current[...,1:]
            x=t.cat((cmd[...,None]/.08,seen/self.sense,point/self.scale),-1)
            h=self.memory(x.reshape(-1,14),h.reshape(-1,112)).view_as(h)
            f=point+self.scale*self.next(h).tanh()*3.
            ip=t.stack([abs(f[...,5]),abs(f[...,4])],-1)
            maximum=t.maximum(ip,t.stack([f[...,6],f[...,8]],-1))
            mean=t.stack([f[...,7],f[...,9]],-1).relu()
            grid=t.stack((maximum,t.minimum(mean,maximum.square())),-1).flatten(-2)
            current=t.cat((cmd[...,None],f[...,:6],grid),-1)
        return state,h,current

    def assimilate(self,old,new,previous,received,executed):
        # Inference for one history. executed: [N,8,4] in order (sent, angle, velocity, current).
        if self.method in ("reset","gru"):
            return new
        z,h=old[:2]
        count=z.size(1)
        prev=previous[:,None].expand(-1,count)
        y=received[:,None].expand(-1,count,-1)
        start=h
        assert executed.shape==(len(z),8,4)
        for s in range(8):
            cmd=executed[:,s,0,None].expand(-1,count)
            z,h,point=self.frame(z,start if self.method=="short"else h,prev,y,cmd)
            prev=cmd
            y=executed[:,s,None,1:].expand(-1,count,3)
        proposal,trace,w,prob,l,rho,fast=new
        innovation=(y-point[...,1:4])/self.sense
        gap=(z[...,:8]-proposal[...,:8])/self.fast
        features=t.cat((h,trace,gap.asinh(),innovation.asinh()),-1)
        gate=self.bridge(features).sigmoid()
        fast1=proposal[...,:8]+gate[...,:8]*(z[...,:8]-proposal[...,:8])
        h1=trace+gate[...,8:]*(h-trace)
        # Refresh the current proposal only once. No product of likelihoods from overlapping histories.
        return t.cat((fast1,proposal[...,8:]),-1),h1,w,prob,l,rho,(w[...,None]*fast1).sum(1)

    def stacked(self,x,observed):
        # Batch layout is used solely to obtain each row's own predecessor. The label is never a selector.
        all0=self.infer(x)
        prior=tuple(take(v,True)for v in all0)
        later=tuple(take(v,False)for v in all0)
        z=self.assimilate(tuple(copies(a)for a in prior),later,
                copies(take(x[3],True)),copies(take(x[4],True)),take(observed,False))
        return tuple(pack(a,b)for a,b in zip(prior,z,strict=True))

    def simulate(self,state,last,received,ref,actions,fixed=None):
        z,h=state[:2]
        n,k,L=actions.shape
        width=z.shape[1]
        z=z[:,None].expand(-1,k,-1,-1)
        h=h[:,None].expand(-1,k,-1,-1).contiguous()
        initial=h
        prev=last[:,None,None].expand(n,k,width)
        y=received[:,None,None].expand(n,k,width,3)
        mem=t.zeros_like(prev)
        coeff=self.coeff[0]
        result=[]
        for j in range(L):
            if fixed is None:
                command,mem=law.action(y,ref[:,None,None,j],mem,prev,coeff,actions[:,:,None,j])
                command=command.detach()
                mem=mem.detach()
            else:
                command=fixed[...,j].detach()
            z,h,point=self.frame(z,initial if self.method=="short"else h,prev,y,command)
            y=(point[...,1:4].detach()/self.resolution).round()*self.resolution
            prev=command
            result.append(point)
        return t.stack(result,3)

    def forward(self,x,observed,actions):
        state=self.stacked(x,observed)
        seq=self.simulate(state,x[3],x[4],x[5],actions)
        w=state[2]
        expected=(seq*w[:,None,:,None,None]).sum(2)
        cost,delta=prev.point_cost(seq,x[5],w)
        return state,seq,expected,cost,delta


def losses(model,x,observed,plans,truth,extra,role,same,current):
    state,seq,y,cost,delta=model(x,observed,plans)
    z,h,w,p,logit,rho,fast=state
    norm=prev.norm
    target=t.where(same,.5,role)
    likelihood=fun.binary_cross_entropy_with_logits(logit,target)
    torque=rho*p[:,0]-extra*role
    identification=likelihood+norm((rho-extra)/.035).mean()+.75*(torque/.06).square().mean()
    now=4.*norm((fast-current)/model.fast).mean()
    correct=prev.base.changes(prev.base.metrics(truth,x[5]))
    def terms(a,b):
        err=(a[...,1:]-truth[...,1:])/model.scale
        offset=(b-correct)/model.price
        shift=norm(err).mean()+.6*norm(err[:,1:]-err[:,:1]).mean()
        charge=norm(offset[:,1:]).mean()
        inter=prev.interaction(err)+.3*prev.interaction(offset)
        return 1.1*shift+.45*charge,inter,charge
    single,cross,price=terms(y,delta)
    objective=identification+.55*now+single
    if model.method!="nodiff":
        objective=objective+.25*cross
    if model.method not in NO_CONDITIONAL:
        # The simulator class selects a training error after both alternative trajectories exist.
        mask=role[:,None,None,None]
        branch=mask*seq[:,:,0]+(1.-mask)*seq[:,:,1]
        aux,difference,_=terms(branch,prev.base.changes(prev.base.metrics(branch,x[5])))
        objective=objective+.55*aux
        if model.method not in ("nodiff","individual"):
            objective=objective+.25*difference
    else:
        aux=cross*0.
        difference=aux
    with t.no_grad():
        rms=lambda a:a.square().mean(-1).sqrt().mean()
        stats=t.stack((objective,likelihood,abs(torque).mean(),abs(rho-extra).mean(),
            (p[:,0]-role).square().mean(),1000.*rms(y[...,4]-truth[...,4]),rms(y[...,5]-truth[...,5]),
             price,cross,now,aux,difference))
    return objective,stats


def fetch(m,s):
    f,_,r=files(m,s)
    v=read(r)
    assert v["weight"]==sha(f) and v["source"][str(Path(__file__).relative_to(CODE))]==sha(__file__)
    net=Branch(m)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.cuda().eval()
