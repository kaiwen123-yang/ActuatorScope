"""Differentiable direction with causal revisions, one irrevocable decision per knot.
No normalization over not-yet-measured decisions in the forward policy."""
import numpy as np
from zw_model import Decision,normalize,block,torch,nn
from zy_observe import CLOCKS
class Feedback(Decision):
    def __init__(self,k):
        super().__init__("recurrent"if k=="recurrent"else "joint")
        self.mode=k
        self.sensors=block(220,80,48)
        self.track=nn.GRU(48,56,batch_first=True)
        self.init=nn.Linear(91,56)
        self.condition=block(56+6+12+1,48,6)
        self.direction=block(56+6+180,96,6)
        self.register_buffer("cuts",torch.as_tensor(CLOCKS-24,dtype=torch.long))
    def initial_plan(self,h,p,o,y,r):
        v,g,active=super().forward(h,p,o,y,r)
        return v,g,active,self.init(p)
    def update(self,context,v,g,entry):
        # [case, knot, time feature], no cross-knot aggregation.
        m=len(context);k=context.shape[1]
        x=torch.cat((context[:,:,None].expand(m,k,30,-1),g,
          self.mask[None,None].expand(m,k,-1,-1),entry[:,None,:,None].expand(-1,k,-1,-1)),-1)
        corrected=g+.14*self.condition(x)
        u=self.direction(torch.cat((context,v,corrected.flatten(-2)),-1))
        if self.mode=="read_only":u=u*0.
        return v+.19*u.tanh(),corrected
    def forward(self,h,p,o,y,r,observed):
        # System x paired mechanism x independent sensor realization.
        a,b,c=observed.shape[:3]
        V,G,U,S=self.initial_plan(h,p,o,y,r)
        if self.mode=="static":observed=observed[:,:,:,:1].expand_as(observed)
        def copy(x):
            return x[:,:,None].expand(-1,-1,c,*x.shape[2:]).flatten(0,2)
        z=self.sensors(observed.flatten(0,2))
        ctx=self.track(z,copy(S)[None].contiguous())[0].index_select(1,self.cuts)
        v=copy(V)[:,12:].reshape(-1,8,6)
        g=copy(G)[:,:,12:].reshape(-1,30,8,6).transpose(1,2)
        u,t=self.update(ctx,v,g,copy(U))
        w=torch.cat((copy(V)[:,:12],u.flatten(-2)),-1)
        jac=torch.cat((copy(G)[:,:,:12],t.transpose(1,2).flatten(-2)),-1)
        return w.reshape(a,b,c,60),jac.reshape(a,b,c,30,60),U
    def loss(self,h,p,o,y,r,observed,truth,active):
        v,g,gate=self(h,p,o,y,r,observed)
        # Normalization here only affects the training objective, never a commanded coefficient.
        slope=(truth*normalize(v,.06).unsqueeze(-2)).sum(-1)
        row=(g-truth).square().sum(-1)
        loss=.34*(active*row).mean()+.09*nn.functional.binary_cross_entropy_with_logits(gate,active.mean(2))
        if self.mode!="nocross":
            loss+=.095*((g[:,1]-g[:,0])-(truth[:,1]-truth[:,0])).square().sum(-1).mean()
            loss+=.095*((g[:,:,1]-g[:,:,0])-(truth[:,:,1]-truth[:,:,0])).square().sum(-1).mean()
        worst=torch.logsumexp(28.*((slope+.040)*active-2.*(1.-active)).flatten(-2),-1)/28.
        penalty=(nn.functional.softplus(22.*(slope+.04))*active/22.).sum(-1)/active.sum(-1).clamp_min(1.)
        loss+=3.*worst.mean()+4.*penalty.mean()+.50*slope[...,:2].mean()
        return loss+.025*(v.square().sum(-1)-1.).square().mean()
