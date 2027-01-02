"""Causal motor belief. The extra label is attached to the objective only, never to forward()."""
from tr_model import Mechanism,torch,nn,np,dataset,anchor
from tl_observer import unpack
from mx_trdata import DIR,verify
from mx_tulabel import population
KINDS=("state","latent","plain","separate","point","uncross","direct","fused")
def get_data(split,count=None):
    d=dataset(split,count)
    with np.load(verify(DIR/"tulabel"/"summary")/(split+".npz"))as f:
        assert np.array_equal(f["parents"],np.asarray(population(split)))
        a=torch.from_numpy(f["z"][:len(d["x"])])
    # One padded column in supervision Y stores the time-independent context. No input is extended.
    z=torch.nn.functional.pad(a,(0,9))[:,None,None,:,None,:,None].expand(*d["y"].shape[:-1],1)
    d["y"]=torch.cat([d["y"],z],-1)
    return d
class Belief(Mechanism):
    def __init__(self,name,scale):
        assert name in KINDS
        super().__init__("junction" if name=="fused"else "direct" if name in ("direct","plain") else "aux",scale)
        self.variant=name
        self.head=nn.Sequential(nn.Linear(288+70,192),nn.SiLU(),nn.Linear(192,160),nn.SiLU(),nn.Linear(160,134))
        self.output.register_forward_pre_hook(self.keep_history)
        weight=torch.ones((4,67))
        weight[:,1:7]=2.
        weight[0,0]=4.;weight[1:,0]=0.
        self.register_buffer("cost_weight",weight)
        self.register_buffer("valid_rate",self.mask_time&(torch.arange(76)[None,:]>=3))
    def keep_history(self,layer,args):
        self._history=args[0]
    def forward(self,x,p,g,k,h0=None):
        z,q,h,sign,u=super().forward(x,p,g,k,h0)
        hist=self._history;self._history=None
        prior=unpack(x,p,g)[1]
        a=(z-prior-self.n_res0[k,None])/self.n_res1[k,None]
        b=(u-anchor(x,prior,self.parameters_si)-self.n_inner0[k,None])/self.n_inner1[k,None]
        if self.variant in ("latent","plain","direct"):
            b=torch.zeros_like(b)
        if self.variant in ("latent","plain"):
            a=torch.zeros_like(a)
        z0=torch.cat((hist,a.clamp(-9.,9.),b.clamp(-9.,9.)),-1)
        if self.variant=="separate":z0=z0.detach()
        value=self.head(z0)
        loc,raw=value.split(67,-1)
        logvar=raw.clamp(-5.,2.)if self.variant!="point"else raw*0.
        return z,q,h,sign,u,loc,logvar
    def objective(self,x,p,g,y,hidden,k):
        labels=y[:,:67,22]
        y=y[...,:22]
        z,q,_,logit,u,loc,variance=self(x,p,g,k)
        mask=self.mask_time[k]
        C=torch.cat((y[...,:16],x[...,14:26]),-1)
        cur=(z-y)/self.n_res1[k,None];pred=(q[:,:-1]-C[:,1:])/self.n_rate1[k,None]
        def smooth(a,weight):
            e=(a.square()+.015).sqrt()
            return ((e.mean(-1)+.32*e[...,15]+.18*e[...,12:15].mean(-1))*weight).sum()/weight.sum()
        base=smooth(cur,mask);ahead=smooth(pred,mask[:,1:])
        def cross(e):
            v=e.reshape(-1,2,2,*e.shape[-2:]);d=v[:,1]-v[:,0]
            return d[:,1]-d[:,0]
        paired=smooth(cross(cur),mask[::4])+.45*smooth(cross(pred),mask[::4,1:])
        delta=(u-hidden)/self.n_inner1[k,None]
        hidden_loss=(((delta.square()+.01).sqrt().mean(-1))*mask).sum()/mask.sum()
        a=logit.reshape(-1,2,2,76)
        value=.5*(nn.functional.softplus(a[:,0])+nn.functional.softplus(-a[:,1]))
        w=mask[::4,None].float()
        info=(value*w).sum()/w.sum()/2.
        loss=base+.45*ahead+.050*info
        if self.variant!="uncross":loss=loss+.12*paired
        if self.variant not in ("direct","plain"):loss=loss+.35*hidden_loss
        error=(loc-labels[:,None]).square()
        likelihood=.5*(error*(-variance).exp()+variance)
        weight=self.cost_weight[k,None]*self.valid_rate[k,:,None]
        P=(likelihood*weight).sum()/weight.sum()
        joint=.36*P if self.variant=="plain"else loss+.36*P
        report=torch.stack((joint,base,ahead,paired,P,info)).detach()
        return joint,report
def summary(v):
    z=torch.stack([item[5]for item in v])
    m=z.mean(0)
    spread=torch.stack([item[6].exp()for item in v]).mean(0)+(z-m).square().mean(0)
    return m,spread.clamp_min(1.e-6).sqrt()
