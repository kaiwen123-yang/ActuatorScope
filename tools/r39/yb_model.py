"""History-conditioned differential of the actuator, strictly linear in any proposed issued sequence.
The sensor block at t can only see wire changes through t-1. The controller may query this block online."""
from zt_model import LocalMap,nn,torch,put,block
import numpy as np
KINDS=("joint","direct","conditional","static","memoryless","nocross","recurrent","wide","winner","physical","no_sensor")
class Port(LocalMap):
    def __init__(self,k,s):
        assert k in KINDS
        super().__init__(k,s)
        del self.axis,self.allow,self.scale
        self.drift=block(80,96,61)
        self.D=nn.Linear(61,64,bias=False)
        self.O=nn.Linear(64,43,bias=False)
        self.meter=nn.Linear(64,12,bias=False)
        self.register_buffer("free",(torch.arange(39)[None,:,None]>0).float())
        self.register_buffer("readout",torch.ones(61))
        if k=="no_sensor":self.readout[49:]=0.
    def dynamics(self,c,W):
        n,t,d,p=W.shape
        assert t==39 and d==61
        if self.kind=="physical":return W
        raw=W.transpose(-1,-2)/self.w0
        pre,post=self.mod(c).chunk(2,-1)
        z=self.D(raw)*(1.+pre.tanh()[:,:,None])
        if self.kind=="recurrent":
            # Difference from zero excitation removes all autonomous drift of the nonlinear comparison model.
            def run(x):return self.rate(x.transpose(1,2).reshape(n*p,39,64))[0].reshape(n,p,39,64).transpose(1,2)
            u=run(z)-run(z*0.)
        elif self.kind=="memoryless":u=z
        else:
            K=self.memory(c)
            u=torch.einsum("nhts,nskhr->ntkhr",K,z.reshape(n,39,p,8,8)).flatten(-2)
        a=u*(1.+post.tanh()[:,:,None])
        y=self.O(a)*self.w1[:43]
        # Meter first, command later. This slice is a structural one-interval delay.
        delta=self.meter(a[:,:-1])*self.w1[49:]
        obs=torch.cat((torch.zeros_like(delta[:,:1]),delta),1)
        if self.kind=="no_sensor":obs=obs*0.
        return torch.cat((W[:,:,:43]+y.transpose(-1,-2),W[:,:,43:49],W[:,:,49:]+obs.transpose(-1,-2)),2)
    def costs(self,c,z,G,past,pre):
        v=z[:,:,15:30];w=G[:,:,15:30]
        def summed(x):
            return torch.cat((x[:,:,0:1].sum(1),x[:,:21,:1].sum(1),x[:,:,1:3].sum((1,2)).unsqueeze(1),
                x[:,:21,1:3].sum((1,2)).unsqueeze(1),x[:,:,3:].sum(1)),1)
        rms=((summed(v*v)+pre)/self.span).clamp_min(1.e-16).sqrt()
        M=summed(v[...,None]*w)/(rms*self.span)[...,None]
        obs=torch.cat((past[:,None],z[:,:,30:43]),1)
        r,k=self.prefix(c[:,0]).chunk(2,-1)
        slack=(obs.amax(1,keepdim=True)-obs)/self.p0
        logits=torch.cat((r[:,None],self.location(c)),1)-(1.+4.*k.sigmoid())[:,None]*torch.log1p(slack)
        prob=logits.softmax(1)
        if self.kind=="winner":
            weight=(obs==obs.amax(1,keepdim=True)).to(c.dtype)
            weight=weight/weight.sum(1,keepdim=True)
        else:weight=prob
        extrema=(weight[:,1:,:,None]*G[:,:,30:43]).sum(1)
        tail=z[:,33:,30].argmax(-1,keepdim=True)
        release=torch.gather(G[:,33:,30],1,tail[...,None].expand(-1,1,G.shape[-1]))
        A=torch.cat((M[:,:4],extrema[:,:1],release,M[:,4:],extrema[:,1:]),1)
        return A,prob.transpose(1,2)
    def forward(self,h,p,r,v,W,past,square):
        n,g=h.shape[:2];flat=lambda q:q.flatten(0,1)
        h0=self.read(self.frame(flat(h)),self.seed(flat(p))[None].contiguous())[1]
        c=self.run(flat(r),h0)[0]
        if self.kind=="static":c=c*0.
        delta=self.drift(c)*self.center
        adjust=torch.cat((delta[:,:,:43],delta[:,:,43:49]*self.free,delta[:,:,49:]),-1)
        z,J=self.project(flat(v)+adjust,self.dynamics(c,flat(W)))
        G,P=self.costs(c,z,J,flat(past),flat(square))
        return tuple(q.reshape(n,g,*q.shape[1:])for q in (z,J,G,P))
    def loss(self,h,p,r,v,W,past,square,level,truth,actual,pk,mask):
        z,T,G,prob=self(h,p,r,v,W,past,square)
        hub=lambda a:torch.sqrt(.04+a.square())-.2
        e=(G-actual)/self.g0[:,None]
        loss=.40*(hub((z-level)/self.center)*self.readout).mean()+.53*hub(e).mean()
        A=(actual/self.g0[:,None]).unflatten(-1,(-1,48));B=(G/self.g0[:,None]).unflatten(-1,(-1,48))
        d=nn.functional.cosine_similarity(A,B,dim=-1,eps=.03)
        act=(A.square().mean(-1)>.001).float()
        loss+=.28*((1.-d)*act).mean()+.23*hub(e[:,:,:4]).mean()
        wave=hub((T-truth)/self.w1[:,None])*mask[:,:,None]*self.readout[:,None]
        loss+=.54*wave[:,:,:,:43].mean()+.35*wave[:,:,:,49:].mean()
        if self.kind!="winner":loss+=.067*(-pk*prob.clamp_min(1.e-9).log()).sum(-1).mean()
        if self.kind!="nocross":
            delta=((G[:,1]-G[:,0])-(actual[:,1]-actual[:,0]))/self.inc[:,None]
            loss+=.24*hub(delta).mean()
        return loss
