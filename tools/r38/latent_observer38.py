"""Estimate physical hypotheses using only issued commands and delivered measurements."""
import numpy as np
import torch as t
from torch import nn
from core38 import SEEDS,load,sha,read
from latent_data38 import N
from base37 import SCALE,UNIT
import latent_mechanics38 as dyn

METHODS=("belief","point","nodiff","neural","history","signals")
NAMES=("angle","velocity","load","rate","current","reference","fast","slow",
       "inertia","stiffness","clearance","damping","friction","relaxation","tx","rx",
       "mixture","asymmetry","hardening","coupling","pole","limit","drag","external")
STATE_SCALES=(.003,.17,.006,.62,.085,.012,.42,.42,.002,35.,.002,.06,.05,1.4,
              1.5,1.,.15,.14,.18,.26,13.,.23,.004,.028)
WIDTH=256


def signals(command,packet,reference):
    # The prior for each packet is locked before that packet enters the history.
    n,H=command.shape
    m=H-48
    assert m>=8 and packet.shape==(n,H,3)
    assert set(reference)=={"context","coast","rx","evidence"}
    scale=SCALE[:3]
    u=command[:,47:].astype("f")/.08
    r=packet[:,47:].astype("f")/scale
    c,e=reference["coast"],reference["evidence"]
    assert c.shape==(n,m,49) and e.shape==(n,m//8,8,19)
    np.testing.assert_allclose(c[...,0],u[:,1:],rtol=2.e-6,atol=1.e-7)
    np.testing.assert_allclose(reference["rx"],r[:,1:],rtol=2.e-6,atol=1.e-7)
    # Four current values, four differences and four locally scaled innovations.
    a,b=r[:,1:],r[:,:-1]
    local=np.concatenate((u[:,1:,None],a,np.diff(u,axis=1)[...,None],a-b,
          (u[:,1:]-a[...,0])[...,None],(u[:,:-1]-a[...,0])[...,None],
          (a[...,0]-b[...,0]-.375*(a[...,1]+b[...,1]))[...,None]*15.,
          (a[...,2]-b[...,2])[...,None]*3.),-1)
    assert local.shape==(n,m,12)
    context=np.broadcast_to(reference["context"][:,None],(n,m,18))
    prior=c[...,1:].reshape(n,m,8,6)
    residual=np.arcsinh(20.*(a[:,:,None]-prior[...,:3])).reshape(n,m,24)
    # Hold the last completed block. Publication of its features precedes the next prediction.
    block=np.column_stack([np.zeros((n,1,24),"f"),e[...,[16,4,11]].reshape(n,m//8,24)])
    index=(np.arange(m)+1)//8
    phase=np.broadcast_to(np.stack([index>0,((np.arange(m)+1)%8)/8.],1).astype("f"),(n,m,2))
    x=np.concatenate([local,context,c[...,1:],residual,block[:,index],phase],-1)
    assert x.shape==(n,m,128) and np.isfinite(x).all()
    return x.clip(-20.,20.).astype("float16")


def scales():
    # Six combinations, ordered zero/light, zero/heavy, positive/light, positive/heavy, negative/light, negative/heavy.
    midpoint=np.array([0,0,0,0,0,0,0,0,0,115.,.00565,.21,.15,3.5,9.5,3.,
                        .44,0.,.42,.68,114.,2.27,.011,0.],"f")
    span=np.array([.022,2.,.034,6.,1.3,.2,1.,1.,0.,94.,.00555,.16,.15,3.5,8.8,3.,
                   .44,.41,.42,.68,48.,.74,.011,0.],"f")
    a,b=(np.tile(q,(6,1)) for q in (midpoint,span))
    a[:,8]=[.007,.01525]*3
    b[:,8]=[.0035,.00475]*3
    a[2:,23]=[.095,.095,-.095,-.095]
    b[2:,23]=.062
    return a,b


class Observer(nn.Module):
    def __init__(self,method):
        super().__init__()
        assert method in METHODS
        self.method=method
        mid,span=scales()
        for label,arr in (("mid",mid),("span",span),("units",STATE_SCALES),
                          ("step_scale",(.004,.25,.15,.004,.11,.13)),("readout",SCALE),("resolution",UNIT)):
            self.register_buffer(label,t.tensor(arr,dtype=t.float32))
        mask=t.ones(128)
        if method=="signals":
            mask[30:]=0.  # The first 48-packet prior is still shared.
        self.register_buffer("mask",mask)
        self.front=nn.Sequential(nn.Linear(128,192),nn.LayerNorm(192),nn.SiLU(),
                                 nn.Linear(192,192),nn.SiLU())
        self.gru=nn.GRU(192,WIDTH,2,batch_first=True)
        self.fuse=nn.Sequential(nn.Linear(WIDTH+192,384),nn.LayerNorm(384),nn.SiLU(),
                nn.Linear(384,256),nn.SiLU())
        self.head=nn.Linear(256,150)
        with t.no_grad():
            self.head.weight.mul_(.14)
            self.head.bias.zero_()
        if method=="neural":
            # Direct dynamics has all the auxiliary teachers and access to the inferred latent coordinates.
            self.initial=nn.Linear(256+24+3,160)
            self.advance=nn.GRUCell(4,160)
            self.out=nn.Linear(160,6)

    def read(self,x,packet,skip=1,initial=None):
        # x: time after calibration, packet: unscaled SI observations aligned with x.
        assert x.ndim==3 and x.shape[:2]==packet.shape[:2]
        u=self.front(x.float()*self.mask)
        seq,last=self.gru(u.contiguous(),initial)
        start=(x.size(1)-1)%skip
        join=t.cat([seq[:,start::skip],u[:,start::skip]],2)
        fused=self.fuse(join)
        output=self.head(fused).float()
        logits=output[:,:,:6]
        props=self.mid+self.span*output[:,:,6:].unflatten(2,(6,24)).tanh()
        a,v,i=packet[:,start::skip].float().unbind(-1)
        motor=props[...,0]+a[...,None]
        pos=t.stack((motor,props[...,1]+v[...,None],motor+props[...,2],
             props[...,3]+v[...,None],props[...,4]+i[...,None]),-1)
        latent=t.cat([pos,props[...,5:]],-1)
        return logits,latent,fused.float(),last

    def state(self,x,packet):
        p,w,h,_=self.read(x,packet,x.size(1))
        return p[:,0].softmax(-1),w[:,0],h[:,0]

    def mixture(self,weights,latent,mode=None):
        mode=mode or self.method
        if mode=="point" or mode=="collapse":
            latent=(weights[...,None]*latent).sum(1,keepdim=True)
            weights=t.ones_like(weights[:,:1])
        if mode=="map":
            index=weights.argmax(1)
            latent=latent.gather(1,index[:,None,None].expand(-1,1,24))
            weights=t.ones_like(weights[:,:1])
        if mode=="uniform":
            weights=t.ones_like(weights)/weights.shape[-1]
        return weights,latent

    def neural_init(self,p,state,fused,y):
        z=(state*p[...,None]).sum(1)/self.units
        return self.initial(t.cat((fused,.1*z,y/self.readout[:3]),-1)).tanh()

    def neural_advance(self,h,u,y):
        # Measurement is the previous prediction once a rollout has started.
        h=self.advance(t.cat((u[:,None]/.08,y/self.readout[:3]),1),h)
        pred=self.out(h).float()*self.readout
        return h,pred

    def given(self,p,state,fused,prev,y,plans,mode=None):
        if self.method=="neural":
            n,k,length=plans.shape
            hidden=self.neural_init(p,state,fused,y).repeat_interleave(k,0)
            obs=y.repeat_interleave(k,0)
            series=[]
            for u in plans.flatten(0,1).unbind(-1):
                hidden,response=self.neural_advance(hidden,u,obs)
                series.append(response)
                obs=response[:,:3]
            return p.new_ones(n,1),t.stack(series,1).view(n,k,1,length,6)
        weights,worlds=self.mixture(p,state,mode)
        return weights,dyn.predict(worlds,prev,plans)

    @t.no_grad()
    def control(self,p,state,fused,prev,y,ref,offsets,coeff,mode=None):
        if self.method!="neural":
            weights,worlds=self.mixture(p,state,mode)
            return weights,dyn.feedback(worlds,prev,offsets,y,ref,coeff)
        import laws37
        n,k,h=offsets.shape
        hidden=self.neural_init(p,state,fused,y).repeat_interleave(k,0)
        observations=y[:,None].expand(-1,k,-1)
        previous=prev[:,None].expand(-1,k)
        mem=t.zeros_like(previous)
        seq=[]
        for j in range(h):
            u,mem=laws37.action(observations,ref[:,j,None],mem,previous,coeff[None],offsets[:,:,j])
            hidden,v=self.neural_advance(hidden,u.reshape(-1),observations.reshape(-1,3))
            v=v.view(n,k,6)
            observations=(v[:,:,:3]/self.resolution).round()*self.resolution
            previous=u
            seq.append(t.cat((u[...,None],v),-1))
        return p.new_ones(n,1),t.stack(seq,2)[:,:,None]


def fetch(method,seed,device="cuda"):
    assert method in METHODS and seed in SEEDS
    f=N/"models"/f"{method}_{seed}.pt"
    stamp=read(f.with_suffix(".json"))
    assert stamp["sha"]==sha(f) and stamp["name"]==method and stamp["seed"]==seed
    net=Observer(method)
    net.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return net.to(device=device).eval()
