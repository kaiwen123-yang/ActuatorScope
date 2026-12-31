"""Differentiate through truncated dual ascent on the common descent direction."""
from kv_learn import torch,nn
import numpy as np
def block(a,h,b):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,b))
def normalize(x,eps=1.e-5):return nn.functional.normalize(x,dim=-1,eps=eps)
class Decision(nn.Module):
    def __init__(self,k):
        super().__init__();self.kind=k
        self.start=block(91,80,64)
        self.history=nn.GRU(197,64,batch_first=True)
        self.temporal=nn.GRU(104,64,batch_first=True)
        self.mask=nn.Parameter(torch.randn(30,12)*.15)
        self.obs=nn.Linear(64,32)
        self.correct=block(24+32+8+12,64,32)
        self.j=nn.Linear(32,6);self.prior=nn.Linear(32,2)
        self.direct=nn.Linear(64,6)
        self.extra=nn.GRU(32,32,batch_first=True)
        self.register_buffer("keep",torch.cat([torch.zeros(12),torch.ones(48)]))
        self.register_buffer("importance",torch.tensor([.55,.9,.15,.15]+[0.]*26))
    def solve(self,a,b,steps=22):
        # Smooth, truncated solution. Not an assertion of feasibility.
        M=a@a.transpose(1,2)
        for _ in range(steps):
            w=b.softmax(-1)
            b=b-2.5*(M@w.unsqueeze(-1)).squeeze(-1)
        return -normalize((b.softmax(-1)[:,None]@a).squeeze(1),.03)
    def forward(self,h,p,x,y,r):
        n,g=h.shape[:2];b=n*g
        T=self.history(h.flatten(0,1),self.start(p.flatten(0,1))[None].contiguous())[1]
        o=self.temporal(x.flatten(0,1),T)[0]
        A=y.flatten(0,1)
        q=A.reshape(b,4,30,10,6).permute(0,2,3,1,4).reshape(b,30,10,24)
        observe=self.obs(o)[:,None].expand(-1,30,-1,-1)
        base=self.mask[None,:,None].expand(b,-1,10,-1)
        token=torch.cat((q,observe,r.reshape(b,30,1,8).expand(-1,-1,10,-1),base),-1)
        z=self.correct(token)
        if self.kind=="recurrent":
            z=self.extra(z.reshape(-1,10,32))[0].reshape(b,30,10,32)
        row=self.prior(z.mean(2))
        gate,offset=row[...,0],row[...,1]
        pre=A.mean(1)
        approx=normalize((pre+.20*self.j(z).reshape(b,30,60))*self.keep,.05)
        it=self.importance+nn.functional.logsigmoid(gate)+1.7*offset.tanh()
        u=self.solve(approx,it)
        if self.kind=="direct":u=normalize(self.direct(o).reshape(b,60)*self.keep,.03)
        return u.reshape(n,g,60),approx.reshape(n,g,30,60),gate.reshape(n,g,30)
    def loss(self,h,p,x,y,r,truth,active):
        z,G,t=self(h,p,x,y,r)
        weight=active.mean(2)
        error=(G[:,:,None]-truth).square().sum(-1)
        obj=.44*(error*active).mean()+.13*nn.functional.binary_cross_entropy_with_logits(t,weight)
        if self.kind!="nocross":
            # Difference of the direction field under a matched change of mechanism.
            d=G[:,1]-G[:,0]-(truth[:,1]-truth[:,0]).mean(1)
            obj+=.11*d.square().sum(-1).mean()
        if self.kind!="forecast":
            slope=(truth*z[:,:,None,None]).sum(-1)
            # All non-flat rows count. Use two noise traces and a smooth approximation of the largest loss.
            bad=(slope+.045)*active-2.*(1.-active)
            worst=torch.logsumexp(26.*bad.flatten(-2),-1)/26.
            tail=(nn.functional.softplus((slope+.045)*24.)*active/24.).sum(-1)/active.sum(-1).clamp_min(1.)
            obj+=3.*worst.mean()+4.*tail.mean()+.46*slope[...,:2].mean()
        return obj
