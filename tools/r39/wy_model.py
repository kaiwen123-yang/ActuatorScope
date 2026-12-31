"""Same actuator estimator with separate causal command and plant corrections.
K is computed with the legal state; measured finite responses appear only in the training loss."""
from zt_model import LocalMap,nn,torch
KINDS=("joint","direct","layer","loss","nocross","recurrent","level","slope")
def apply_kernel(K,level,derivative):
    n=K.shape[0]
    E=torch.cat((level[:,:,43:,None],derivative[:,:,43:]),-1).reshape(n,234,61)
    R=torch.bmm(K.reshape(n,1677,234),E).reshape(n,39,43,61)
    return R[...,0],R[...,1:]
def joined(x,y):
    return torch.cat((x[:,:,:43]+y,x[:,:,43:]),2)
class WireMap(LocalMap):
    def __init__(self,kind,s):
        assert kind in KINDS
        super().__init__(kind,s)
        self.register_buffer("free",torch.arange(39)[None,:,None]>0)
    def forward(self,h,p,r,v,W,past,K,square):
        n,g=h.shape[:2];flat=lambda q:q.flatten(0,1)
        h0=self.read(self.frame(flat(h)),self.seed(flat(p))[None].contiguous())[1]
        c=self.run(flat(r),h0)[0]
        X=flat(v);J=flat(W)
        delta=self.drift(c)*self.center
        # The first command after the last received packet is already committed for neutral planning.
        du=delta[:,:,43:]*self.free
        delta=torch.cat((delta[:,:,:43],du),-1)
        dJ=self.dynamics(c,J)-J
        a=X+delta;b=J+dJ
        if self.kind not in ("direct","loss"):
            wire,rate=apply_kernel(flat(K),delta,dJ)
            if self.kind!="slope":a=joined(a,wire)
            if self.kind!="level":b=joined(b,rate)
        z,T=self.project(a,b)
        G,sd,P=self.aggregate(c,z,T,flat(past),flat(square))
        return tuple(q.reshape(n,g,*q.shape[1:])for q in (z,T,G,sd,P))
    def loss(self,h,p,r,x,W,past,K,square,level,truth,actual,noise,pk):
        z,T,G,sig,prob=self(h,p,r,x,W,past,K,square)
        hub=lambda a:torch.sqrt(.04+a.square())-.2
        e=(G-actual)/self.g0[:,None]
        loss=.33*hub((z-level)/self.center).mean()+.52*hub(e).mean()
        A=actual/self.g0[:,None];B=G/self.g0[:,None]
        d=nn.functional.cosine_similarity(A,B,dim=-1,eps=.03)
        mask=(A.square().mean(-1)>.001).float()
        loss+=.20*((1.-d)*mask).mean()+.23*hub(e[:,:,:4]).mean()
        loss+=.57*hub((T-truth)/self.w1[:,None]).mean()
        loss+=.075*(-pk*prob.clamp_min(1.e-9).log()).sum(-1).mean()
        if self.kind!="nocross":
            delta=((G[:,1]-G[:,0])-(actual[:,1]-actual[:,0]))/self.inc[:,None]
            loss+=.24*hub(delta).mean()
        mse=(e.detach().square()+(noise/self.g0[:,None]).square()).mean(-1)
        loss+=.06*(sig.log()+.5*mse/sig.square()).mean()
        if self.kind not in ("direct","layer"):
            # Error decomposition includes the cross term. Penalizing only the sum lets errors cancel.
            ez=(z-level).flatten(0,1);ej=(T-truth).flatten(0,1)
            a,b=apply_kernel(K.flatten(0,1),ez,ej)
            for total,part,s,weight in ((ez,a,self.center,.13),(ej,b,self.w1[:,None],.24)):
                norm=s[:43]
                loss+=weight*(hub(part/norm).mean()+hub((total[:,:,:43]-part)/norm).mean())
        return loss
