"""Causal local response operator and peak-location distribution.
The Jacobian is an estimate of a measured finite response, not a future oracle.
"""
import numpy as np
from kv_learn import torch,nn
from zs_basis import matrix
def block(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
def put(net,k,x):net.register_buffer(k,torch.as_tensor(x,dtype=torch.float32))
class LocalMap(nn.Module):
    def __init__(self,k,s):
        super().__init__();self.kind=k
        for q in ("center","w0","w1","g0","inc","p0"):put(self,q,s[q])
        self.seed=block(67,96,80);self.frame=block(197,96,80)
        self.read=nn.GRU(80,80,batch_first=True)
        self.run=nn.GRU(104,80,batch_first=True)
        self.drift=block(80,96,49)
        self.D=nn.Linear(55,64,bias=False);self.O=nn.Linear(64,49,bias=False)
        self.mod=block(80,96,128);self.damping=nn.Linear(80,8)
        self.rate=nn.GRU(64,64,batch_first=True)
        self.location=nn.Linear(80,13);self.prefix=block(80,64,26)
        self.scale=block(80,96,30)
        put(self,"axis",matrix().reshape(39,6,60).transpose(0,2,1))
        t=np.arange(39);lag=t[:,None]-t[None]
        put(self,"sign",np.stack([np.where(lag<0,0.,1.-2.*(lag%2)if k<0 else 1.)
             for k in (1,1,-1,1,1,-1,1,1)]))
        put(self,"a0",np.array([.004,.22,.32,.57,.74,.80,.9,.96]))
        put(self,"allow",np.cumsum(abs(matrix().reshape(39,6,60)).sum(1),axis=0)>0.)
        put(self,"span",np.r_[64,26,64,26,np.full(12,64.)])
    def memory(self,c):
        m=(torch.logit(self.a0)+1.7*self.damping(c).tanh()).sigmoid().transpose(1,2).clamp(.001,.994)
        v=m.log().cumsum(-1)
        return (v[:,:,:,None]-v[:,:,None,:]).clamp(max=0.).exp()*(1.-m[:,:,None])*self.sign
    def dynamics(self,c,W):
        n=len(c)
        x=torch.cat([(W.transpose(-1,-2)/self.w0).clamp(-30.,30.),self.axis[None].expand(n,-1,-1,-1)],-1)
        pre,post=self.mod(c).chunk(2,-1)
        z=self.D(x)*(1.+pre.tanh()[:,:,None])
        if self.kind=="recurrent":
            # Same legal tensor per column; prohibit noncausal response to a reference not yet sent.
            u=self.rate(z.transpose(1,2).reshape(n*60,39,64))[0].reshape(n,60,39,64).transpose(1,2)
            u=u*self.allow[None,:,:,None]
        else:
            K=self.memory(c)
            u=torch.einsum("nhts,nskhr->ntkhr",K,z.reshape(n,39,60,8,8)).flatten(-2)
        d=self.O(u*(1.+post.tanh()[:,:,None]))*self.w1
        return W+d.transpose(-1,-2)
    def project(self,v,W):
        # Consistent means, root-mean-squares and peaks, including derivatives at the same selection.
        m=v[:,:,:15];g=W[:,:,:15];r=v[:,:,15:30];gr=W[:,:,15:30]
        choose=r>=abs(m)
        rr=torch.maximum(r,abs(m));rg=torch.where(choose[...,None],gr,g*m.sign()[...,None])
        pk=v[:,:,30:43];hp=W[:,:,30:43]
        bound=torch.cat((torch.zeros_like(pk[:,:,:1]),rr[:,:,3:]),-1)
        db=torch.cat((torch.zeros_like(hp[:,:,:1]),rg[:,:,3:]),2)
        level=torch.maximum(pk,bound)
        J=torch.where((pk>=bound)[...,None],hp,db)
        return torch.cat((m,rr,level,v[:,:,43:]),-1),torch.cat((g,rg,J,W[:,:,43:]),2)
    def aggregate(self,c,z,G,past,pre):
        v=z[:,:,15:30];w=G[:,:,15:30]
        def summed(x):
            return torch.cat((x[:,:,0:1].sum(1),x[:,:21,:1].sum(1),x[:,:,1:3].sum((1,2)).unsqueeze(1),
                x[:,:21,1:3].sum((1,2)).unsqueeze(1),x[:,:,3:].sum(1)),1)
        rms=((summed(v*v)+pre)/self.span).clamp_min(1.e-16).sqrt()
        M=summed(v[...,None]*w)/(rms*self.span)[...,None]
        obs=torch.cat((past[:,None],z[:,:,30:43]),1)
        r,k=self.prefix(c[:,0]).chunk(2,-1)
        # Estimated probabilities over the immutable prefix and 39 future intervals.
        slack=(obs.amax(1,keepdim=True)-obs)/self.p0
        logits=torch.cat((r[:,None],self.location(c)),1)-(1.+4.*k.sigmoid())[:,None]*torch.log1p(slack)
        prob=logits.softmax(1)
        if self.kind=="winner":
            weight=(obs==obs.amax(1,keepdim=True)).to(c.dtype)
            weight=weight/weight.sum(1,keepdim=True)
        else:weight=prob
        extrema=(weight[:,1:,:,None]*G[:,:,30:43]).sum(1)
        tail=z[:,33:,30].argmax(-1,keepdim=True)
        release=torch.gather(G[:,33:,30],1,tail[...,None].expand(-1,1,60))
        A=torch.cat((M[:,:4],extrema[:,:1],release,M[:,4:],extrema[:,1:]),1)
        sd=.04+nn.functional.softplus(self.scale(c.mean(1))).clamp(max=15.)
        return A,sd,prob.transpose(1,2)
    def forward(self,h,p,r,v,W,past,square):
        n,g=h.shape[:2];flat=lambda q:q.flatten(0,1)
        h0=self.read(self.frame(flat(h)),self.seed(flat(p))[None].contiguous())[1]
        c=self.run(flat(r),h0)[0]
        if self.kind=="passive":c=c*0.
        a=flat(v)+self.drift(c)*self.center
        b=flat(W)if self.kind=="timing"else self.dynamics(c,flat(W))
        z,J=self.project(a,b)
        G,sd,P=self.aggregate(c,z,J,flat(past),flat(square))
        return tuple(q.reshape(n,g,*q.shape[1:])for q in (z,J,G,sd,P))
    def loss(self,h,p,r,x,W,past,square,level,truth,actual,noise,pk):
        z,T,G,sig,prob=self(h,p,r,x,W,past,square)
        hub=lambda x:torch.sqrt(.04+x.square())-.2
        e=(G-actual)/self.g0[:,None]
        loss=.33*hub((z-level)/self.center).mean()+.52*hub(e).mean()
        # Only active rows carry a directional constraint. Magnitude is supervised on every row.
        A=actual/self.g0[:,None];B=G/self.g0[:,None]
        d=nn.functional.cosine_similarity(A,B,dim=-1,eps=.03)
        mask=(A.square().mean(-1)>.001).float()
        loss+=.20*((1.-d)*mask).mean()+.23*hub(e[:,:,:4]).mean()
        if self.kind!="noresponse":loss+=.57*hub((T-truth)/self.w1[:,None]).mean()
        if self.kind!="winner":loss+=.075*(-pk*prob.clamp_min(1.e-9).log()).sum(-1).mean()
        if self.kind!="nocross":
            delta=((G[:,1]-G[:,0])-(actual[:,1]-actual[:,0]))/self.inc[:,None]
            loss+=.24*hub(delta).mean()
        mse=(e.detach().square()+(noise/self.g0[:,None]).square()).mean(-1)
        loss+=.06*(sig.log()+.5*mse/sig.square()).mean()
        return loss
