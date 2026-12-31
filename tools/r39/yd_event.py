"""A peak is immutable whenever the preceding record wins. Separate that event from time within the suffix."""
from yb_model import Port,nn,torch,put,block,np
STYLES=("event","ordinary","hard","sparse","finite","no_dose","no_pair","sensor","physical_rate","no_packet","strong")
class Event(Port):
    def __init__(self,k,s):
        assert k in STYLES
        super().__init__("joint",s)
        self.style=k
        self.occupancy=block(160+13,96,13)
        put(self,"row",np.r_[4,18:30]);self.row=self.row.long()
        put(self,"tails",np.linspace(-1.,1.,39))
    def dynamics(self,c,W):
        if self.style=="physical_rate":return W
        return super().dynamics(c,W)
    def distribution(self,c,z,past,prob):
        # The prefix and five committed future intervals lie outside the unlocked span.
        peaks=z[:,:,30:43]
        x=torch.cat((past[:,None],peaks),1).transpose(1,2)
        frozen=x[:,:,:6].amax(-1);new=x[:,:,6:].amax(-1)
        gap=torch.asinh((new-frozen)/self.p0)
        shift=self.occupancy(torch.cat((c[:,0],c.mean(1),gap),-1))
        pred=prob[:,:,6:].sum(2).clamp(.00001,.99999)
        p=(torch.logit(pred)+2.*shift.tanh()).sigmoid()
        def norm(q):return q/q.sum(2,keepdim=True).clamp_min(1.e-18)
        early=norm(prob[:,:,:6])
        late=norm(prob[:,:,6:])
        s=self.style
        if s=="ordinary":return prob,prob
        adj=torch.cat(((1.-p[:,:,None])*early,p[:,:,None]*late),2)
        if s=="hard":
            w=(x==x.amax(2,keepdim=True)).to(prob.dtype)
            return adj,norm(w)
        # Keep the event likelihood calibrated, but do not integrate a weak late probability into a false derivative.
        if s=="sparse":
            gate=p
        else:
            threshold=.75 if s=="strong"else .5
            gate=p+((p>=threshold).float()-p).detach()
        if s!="finite":late=norm(late.square())
        return adj,torch.cat(((1.-gate[:,:,None])*early,gate[:,:,None]*late),2)
    def costs(self,c,z,G,past,pre):
        A,prob=super().costs(c,z,G,past,pre)
        q,w=self.distribution(c,z,past,prob)
        f=(G[:,:,30:43]*w[:,:,1:].transpose(1,2)[...,None]).sum(1)
        return torch.cat((A[:,:4],f[:,:1],A[:,5:18],f[:,1:]),1),q
    def exact(self,z,T,past,scale):
        v=torch.cat((past[:,:,None],z[:,:,:,30:43]),2)
        slack=(v-v.amax(2,keepdim=True)).detach()
        # Direct slope under two opposite, finite excitations in the very same control direction.
        J=T[:,:,:,30:43,:48]
        a=slack[:,:,1:,:,None]/scale;b=slack[:,:,0,:,None]/scale
        pos=torch.maximum((a+J).amax(2),b);neg=torch.maximum((a-J).amax(2),b)
        return torch.stack((pos,neg),-1)
    def loss(self,h,p,r,v,W,past,square,level,truth,actual,pk,mask,finite):
        z,T,G,prob=self(h,p,r,v,W,past,square)
        hub=lambda a:torch.sqrt(.04+a.square())-.2
        e=(G-actual)/self.g0[:,None]
        loss=.37*hub((z-level)/self.center).mean()+.49*hub(e).mean()
        A=(actual/self.g0[:,None]).unflatten(-1,(2,48));B=(G/self.g0[:,None]).unflatten(-1,(2,48))
        d=nn.functional.cosine_similarity(A,B,dim=-1,eps=.03)
        act=(A.square().mean(-1)>.001).float()
        loss+=.30*((1.-d)*act).mean()+.32*hub(e[:,:,:4]).mean()
        wave=hub((T-truth)/self.w1[:,None])*mask[:,:,None]
        loss+=.57*wave[:,:,:,:43].mean()+.18*wave[:,:,:,:3].mean()
        if self.style!="no_packet":loss+=(1. if self.style=="sensor"else .35)*wave[:,:,:,49:].mean()
        loss+=.085*(-pk*prob.clamp_min(1.e-12).log()).sum(-1).mean()
        if self.style!="ordinary":
            target=pk[:,:,:,6:].sum(-1)
            pred=prob[:,:,:,6:].sum(-1)
            loss+=.30*(pred-target).square().mean()
        if self.style!="no_pair":
            delta=((G[:,1]-G[:,0])-(actual[:,1]-actual[:,0]))/self.inc[:,None]
            loss+=.23*hub(delta).mean()
        if self.style!="no_dose":
            for i,scale in enumerate((.00003,.00030)):
                v=self.exact(z,T,past,scale)
                err=(v-finite[:,:,i])/self.g0[self.row][:,None,None]
                loss+=.16*hub(err).mean()
        return loss
