"""Correction of a physical hypothesis bank from exactly four delivered packets.
Each hidden setting is an independent observation path. Coupling is in loss(), never across prediction paths."""
from we_bank import GRID,NOISE
import numpy as np
import torch
from torch import nn
MODES=("joint","nodiff","nocross","recurrent","learned","raw")
def layers(a,h,b):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,b))
def fix(m,k,x):m.register_buffer(k,torch.as_tensor(x,dtype=torch.float32))
def applied(P,states,forecast):
    a=P@states
    b=P@forecast.flatten(-2)
    return a,b.reshape(*a.shape[:-1],49,3)
def normalize(x):
    def std(v):
        return np.sqrt(np.mean(np.square(v,dtype=float),axis=tuple(range(v.ndim-1)))).clip(1.e-7).astype("f")
    a=x["received"]
    diff=x["states"].mean(1,keepdims=True)-x["target"]
    err=x["hypothesis"].mean(1,keepdims=True)-x["metrics"]
    base=err.mean(-2,keepdims=True)
    return dict(signal=a.mean((0,1)),spread=a.std((0,1)).clip(1.e-7),s=std(diff),
                common=std(base),action=std(err-base))
def lossfun(x):return torch.sqrt(1.+x*x)-1.
class Posterior(nn.Module):
    def __init__(self,k,s):
        super().__init__()
        assert k in MODES
        self.kind=k
        for name,t in s.items():fix(self,name,t)
        fix(self,"grid",(GRID[:,:3]-[1.,1.,.5])/[.05,.05,.5])
        fix(self,"noise",np.tile(NOISE,4))
        fix(self,"center",[.0315,23.,.95,.28,1.]);fix(self,"width",[.0135,9.,.35,.16,.4])
        self.hidden=layers(18,80,64)
        self.stream=nn.GRU(4,32,batch_first=True)
        self.encoder=layers(16,48,32)
        self.read=nn.Sequential(nn.Linear(64+3+32+1,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2))
        self.pure=layers(64,96,27)
    def forward(self,params,pre,obs,means):
        n,t,_=obs.shape
        state=(params-self.center)/self.width
        z=self.hidden(torch.cat((state[:,None].expand(-1,t,-1),pre[:,None].expand(-1,t,-1),
                                     (obs-self.signal)/self.spread),-1))
        if self.kind=="raw":return self.pure(z).softmax(-1)
        residual=(obs[:,:,None]-means[:,None])/self.noise
        trend=(means-means.mean(1,keepdim=True))/self.noise
        stack=torch.cat((torch.asinh(residual/2.),torch.asinh(trend[:,None].expand_as(residual)/2.)),-1)
        if self.kind=="recurrent":
            q=stack.reshape(n,t,27,2,4,2).transpose(3,4).reshape(-1,4,4)
            local=self.stream(q)[1][0].reshape(n,t,27,32)
        else:local=self.encoder(stack)
        energy=.5*residual.square().sum(-1)
        spread=(energy-energy.amin(-1,keepdim=True)).clamp_min(0.)
        u=torch.cat((z[:,:,None].expand(-1,-1,27,-1),self.grid[None,None].expand(n,t,-1,-1),
                         local,torch.log1p(spread)[...,None]),-1)
        delta,temperature=self.read(u).unbind(-1)
        anchor=-torch.log1p(spread/3.)*(.5+3.5*temperature.sigmoid())
        if self.kind=="learned":anchor=0.*anchor
        return (anchor+5.*torch.tanh(delta/5.)).softmax(-1)
    def loss(self,params,pre,obs,means,states,forecast,truth,cost):
        posterior=self(params,pre,obs,means)
        x,j=applied(posterior,states,forecast)
        err=j-cost;common=err.mean(-2,keepdim=True);centered=err-common
        obj=lossfun((x-truth)/self.s).mean()+.65*lossfun(common/self.common).mean()
        if self.kind!="nodiff":
            obj+=.65*lossfun(centered/self.action).mean()
            if self.kind!="nocross":
                # Pair each observed simulated mechanism with another under the identical exogenous perturbation.
                pair=centered[:,::2]-centered[:,1::2]
                obj+=.3*lossfun(pair/self.action).mean()
        return obj
