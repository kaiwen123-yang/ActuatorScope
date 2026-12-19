"""P15 post-hoc intervention. State-coupled damped residual over each autonomous world."""
import torch
from torch import nn
from fork.p15_world import WorldFork


class StateMap(nn.Linear):
    # Dimension 0:48 is the old unconstrained summary. Explicitly exclude it.
    def forward(self,x):
        return super().forward(x[...,48:])


class Coupled(WorldFork):
    def __init__(self,size,kind):
        super().__init__(size,kind)
        self.initial=StateMap(35,64)
        self.register_buffer("ticks",torch.arange(1,201,dtype=torch.float32))
        self.register_buffer("block",torch.arange(20,dtype=torch.float32)*10.)
        # Direct state corrections are learned in physical coordinates.
        self.limits[2]=.06
        self.limits[3]=.28

    def forward(self,x,disable_state=False,disable_route=False):
        latent,logits,w,z0,decay,key,value=self.identify(x)
        state=latent
        if disable_state:
            state=x["init"]
            z0,g=self.initial(torch.cat((x["token"].new_zeros((*state.shape[:2],48)),
                                      state,x["token"][...,24:35]),-1)).float().chunk(2,-1)
            z0=z0.tanh()
            decay=.72+.27*torch.sigmoid(g)
        ev=x["ev"]
        signed=x["signed"]
        t=self.time.expand_as(signed)*.05
        query=self.query(torch.cat((ev,t[...,None],signed[...,None]/12.),-1))
        b,m,p,k,_=query.shape
        logits_q=(query.flatten(2,3)@key.transpose(-1,-2)).float().reshape(b,m,p,k,12)*.25
        if self.kind=="fork" and not disable_route:
            logits_q=logits_q+.5*x["info"].float()
        mask=x["active"][:,None,None,None]
        att=logits_q.masked_fill(~mask,-1.e4).softmax(-1)*mask
        h=(att.flatten(2,3)@value).reshape(b,m,p,k,24)
        # Equal attention recovers the sum of signed contributions. Nonuniform
        # attention now changes the propagated effect itself, not only a feature.
        directional=(12.*att*x["influence"].float()).sum(-1,keepdim=True)
        motion=self.evolve(torch.cat((query,h,torch.asinh(directional)/4.,signed[...,None]/12.,
                          z0[:,:,None,None,:].expand(-1,-1,p,k,-1)),-1)).float().tanh()
        a=decay[:,:,None,None,:]
        power=a.pow((self.time+1.)[None,None,None,:,None])
        z=power*(z0[:,:,None,None,:]+torch.cumsum((1.-a)*motion/power,dim=3))
        out=self.decode(z).float()
        correction=state-x["init"]
        dq=400.*correction[...,2,None]
        dv=6.*correction[...,3,None]
        # Milliseconds times rad/s gives mrad. The initial error is propagated
        # with a bounded decay time set by the identified gain and inertia.
        tau=(42.+28.*torch.sigmoid(2.*(state[...,15]-state[...,11])))[...,None]
        drift=(dq+dv*self.ticks)*torch.exp(-self.ticks/tau)
        # Piecewise constant neural velocity increment integrated at 1 ms.
        vel=.9*torch.tanh(out[...,0])
        transient=.4*torch.tanh(out[...,1:2])*(self.within-.45)
        impulse=(vel[...,None]+transient).flatten(3).cumsum(-1)
        delta=(12.*torch.tanh(directional.squeeze(-1)/12.))*(1.+out[...,2].tanh())
        trajectory=x["base"].float()+drift[:,:,None]+impulse+delta.repeat_interleave(10,-1)
        forecast=ev.index_select(-1,self.dyn_cols).float()*self.dyn_factor+out[...,3:].tanh()
        return trajectory,forecast,latent,logits,w
