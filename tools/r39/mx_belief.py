"""Shared equation-based P1/P2 forecaster and matched alternative decoders.

Only prepare() may read the pre-issue tape. step() has no observed future input.
The command and previous effective corrections are explicit continuation state.
"""
import numpy as np
import torch
from torch import nn
from mx_linear import plant

WIDTH=96
KINDS=("raw","gru","transformer","hybrid","fonly","uonly","attention","residual")
SCALE_X=np.r_[np.repeat([.055,.15,.055,.15,1.5],6),6.]
SCALE_HISTORY=np.r_[np.repeat([.055,1.5,.055],6),SCALE_X,np.repeat([.006,.4],6)]
SCALE_LABEL=np.r_[np.repeat([.003,.25,.22,.08],6),1.25,1.25,np.repeat([.5,.45],6),1.5]

class Model(nn.Module):
    def __init__(self,kind,h=WIDTH):
        super().__init__()
        assert kind in KINDS
        self.kind=kind
        self.attention=kind in ("attention","transformer")
        self.direct=kind in ("raw","gru","transformer")
        self.h=h
        for name,a in dict(k=plant.K,d=plant.D,kt=plant.KT,sx=SCALE_X,sh=SCALE_HISTORY,
                           cfg=np.r_[np.ones(6),np.full(6,4.),np.ones(7),np.full(18,.4)]).items():
            self.register_buffer(name,torch.as_tensor(a,dtype=torch.float32))
        self.input=nn.Linear(61,h)
        self.context=nn.Sequential(nn.Linear(37,h),nn.SiLU(),nn.Linear(h,h))
        if self.attention:
            self.pos=nn.Parameter(.02*torch.randn(1,10,h))
            self.history=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                h,4,128,dropout=0.,activation="gelu",batch_first=True,norm_first=True),
                num_layers=1,enable_nested_tensor=False)
        else:self.history=nn.GRU(h,h,batch_first=True)
        self.init=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU())
        self.offset=nn.Linear(h,1)
        self.command=nn.Sequential(nn.Linear(31+18,h),nn.SiLU())
        self.recur=nn.GRUCell(h,h)
        self.decoder=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,39))

    def prepare(self,past,config):
        # past[t] = q,i,u_(t-1), a posterior from only prior commands and current q,i, innovation.
        v=past[:,-1]
        z=v[:,18:49]
        # Substitute the received observations at the present boundary.
        x=torch.cat((z[:,:12],v[:,:6],z[:,18:24],v[:,6:12],z[:,30:31]),1)
        if self.kind=="raw":
            past=torch.cat((past[:,:,:18],torch.zeros_like(past[:,:,18:])),2)
            q=v[:,:6];i=v[:,6:12]
            w=(q-past[:,-2,:6])/.05
            x=torch.cat((q,w,q,w,i,torch.zeros_like(v[:,:1])),1)
        h=self.input((past/self.sh).clamp(-12,12))
        ctx=self.context(config/self.cfg)
        if self.attention:
            h=self.history(h+self.pos+ctx[:,None])[:,-1]
        else:h=self.history(h,ctx[None])[0][:,-1]
        h=self.init(h+ctx)
        # Learn a supported offset of the filtered net force, not the held-out mechanism label.
        f=x[:,30:]+2*self.offset(h)
        if self.kind=="raw":f=5*self.offset(h)
        x=torch.cat((x[:,:30],f),1)
        return x,v[:,12:18],torch.zeros_like(v[:,12:18]),h

    def step(self,state,u,mat,g0):
        x,prev,extra,h=state
        q=x[:,12:18];i=x[:,24:30];f=x[:,30:31]
        query=torch.cat((x/self.sx,(u-q)/.025,(u-prev)/.012,prev/.08),1).clamp(-12,12)
        h=self.recur(self.command(query),h)
        y=self.decoder(h)
        # Input at this boundary cannot retroactively change the charge in the previous interval.
        df=4.*y[:,24:25]
        if self.kind=="uonly":df=torch.zeros_like(f)
        fn=f+df
        if self.direct:
            qn=q+.6*(u-prev)+.01*y[:,:6]
            wn=(qn-q)/.05+.1*y[:,18:24]
            inn=i+.65*y[:,6:12]
            tau=inn*self.kt+.4*y[:,12:18]
            rot=qn+tau/self.k
            xx=torch.cat((rot,wn,qn,wn,inn,fn),1)
            extra=torch.zeros_like(prev)
        else:
            bias=.01*y[:,:6]
            if self.kind in ("fonly","residual"):bias=torch.zeros_like(prev)
            xx=torch.bmm(mat,torch.cat((x[:,:30],u+bias,prev+extra,f+.5*df),1).unsqueeze(2)).squeeze(2)
            if self.kind=="residual":
                a,v,qn,wn,inn=xx.split(6,dim=1)
                jump=.005*y[:,:6]
                qn=qn+jump
                wn=wn+.05*y[:,18:24]
                a=a+jump+.2*y[:,12:18]/self.k
                xx=torch.cat((a,v+.05*y[:,18:24],qn,wn,inn+.3*y[:,6:12]),1)
            extra=bias
            a,v,qn,wn,inn=xx.split(6,dim=1)
            tau=(a-qn)*self.k+(v-wn)*self.d
            xx=torch.cat((xx,fn),1)
        # Predict auxiliary contact and within-period maxima separately from observable telemetry.
        out=torch.cat((qn,inn,tau,wn,fn,abs(4.*y[:,25:26]),
                       abs(abs(i+g0/self.kt)+y[:,26:32]*.5),
                       abs(abs(i*self.kt+g0)+y[:,32:38]*.4),abs(4.*y[:,38:39])),1)
        return (xx,u,extra,h),out

    def forward(self,past,config,mat,cmd):
        state=self.prepare(past,config)
        seq=[]
        for u in cmd.unbind(1):
            state,y=self.step(state,u,mat,config[:,6:12])
            seq.append(y)
        return torch.stack(seq,1)

def physical(past,config,mat):
    z=past[:,-1]
    p=z[:,18:49]
    x=torch.cat((p[:,:12],z[:,:6],p[:,18:24],z[:,6:12],p[:,30:]),1)
    return x,z[:,12:18]

def physical_step(state,u,mat,g0):
    x,prev=state
    v=torch.cat((x[:,:30],u,prev,x[:,30:]),1)
    a,w,q,qd,i=torch.bmm(mat,v.unsqueeze(-1)).squeeze(-1).split(6,dim=1)
    cv=lambda v:torch.as_tensor(v,device=x.device,dtype=x.dtype)
    tau=(a-q)*cv(plant.K)+(w-qd)*cv(plant.D)
    xx=torch.cat((a,w,q,qd,i,x[:,30:]),1)
    # Contact decomposition unavailable to the pure linear model. Score only first 25.
    out=torch.cat((q,i,tau,qd,x[:,30:]),1)
    return (xx,u),out
