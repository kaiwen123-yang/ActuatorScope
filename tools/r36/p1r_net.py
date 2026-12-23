"""P1R shared controlled transition. advance never receives the current observation.
All channels entering a forecast are prospective commands, causal physical references or filter state.
"""
import torch as t
from torch import nn
from functools import lru_cache
from p1r_filter import OFFSETS

MODES=('joint','gru','fixed','carry','flat','norest','nopair','open')
TARGET=(800000,2650000)
def replicate(x,n):return x[:,None].expand(-1,n,-1).reshape(-1,x.size(1))
def zero(layer):
    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
def params(m):return sum(a.numel()for a in m.parameters())

class ABC(nn.Module):
    """Two exchanging traces and an error state in motor/load coordinates."""
    def __init__(self,w,mode='joint'):
        super().__init__();self.mode=mode
        self.seed=nn.Sequential(nn.Linear(10,w),nn.SiLU(),nn.Linear(w,2*w))
        self.input=nn.Sequential(nn.Linear(15,w),nn.SiLU(),nn.Linear(w,6*w))
        self.flow=nn.Linear(2*w+4,6*w,bias=False)
        self.force=nn.Sequential(nn.Linear(2*w+19,w),nn.SiLU(),nn.Linear(w,10))
        self.obs=nn.Sequential(nn.Linear(2*w+13,w),nn.SiLU(),nn.Linear(w,4*w+2))
        zero(self.force[-1])
    def initial(self,c):
        m,z=self.seed(c).float().tanh().chunk(2,1)
        return m,z,c.new_zeros(len(c),4)
    def advance(self,state,x,drive=None):
        m,z,err=state
        drive=self.input(x)if drive is None else drive
        a,b,s,r,coupling,transfer=(self.flow(t.cat([m,z,err],1))+drive).float().chunk(6,1)
        m0=m+(.01+.58*s.sigmoid())*(a.tanh()-m)
        z0=z+(.035+.81*r.sigmoid())*(b.tanh()-z)
        if self.mode!='norest':
            idle=(1.+(x[:,:1]/.04).square()+(x[:,2:3]/.06).square()).reciprocal()
            z0=z0*(1.-.31*idle)
        torque=.38*coupling.sigmoid()*(m0-z0+.32*transfer.tanh())
        m=m0-torque;z=z0+torque
        alpha=self.force(t.cat([m,z,err,x],1)).float()
        drive,load,stiff,damp,gap,bias,src,iq,ratio,trust=alpha.split(1,1)
        # 20 ms backward displacement solve. Current and packet-current are distinct channels.
        ang,v,q,w=err.split(1,1)
        ang=ang*.08;v=v*3.;q=q*.08;w=w*3.
        j=(.011+.009*x[:,13:14])*(1.+.37*ratio.tanh())
        h=.02;am=.00145/h**2+.13/h+19.;al=j/h**2+.055/h
        gain=.15+.85*trust.sigmoid()
        xm=(.00145/h*v-19*ang+gain*1.45*drive.tanh())/am
        xl=(j/h*w+gain*.54*load.tanh())/al
        k=8.+171.*stiff.sigmoid()
        imp=k+(.025+.6*damp.sigmoid())/h
        f=(k*(ang-q-.012*gain*gap.tanh())+imp*(xm-xl)+.48*gain*bias.tanh())/(1.+imp*(1./am+1./al))
        da=xm-f/am;dq=xl+f/al
        a1=(ang+da)/.08;q1=(q+dq)/.08
        v1=da/(h*3.);w1=dq/(h*3.)
        next_err=t.cat([a1,v1,q1,w1],1)
        pred=x[:,1:7]+t.cat([a1,v1,gain*src.tanh(),q1,f/1.5,gain*iq.tanh()],1)
        return (m,z,next_err),pred
    def observe(self,state,x,y,o):
        # Measurement is consumed once. Change in reference is available only after A has read it.
        if self.mode=='open':return state
        m,z,err=state
        valid=o[:,9:10]
        innovation=o[:,:3]-y[:,:3];shift=o[:,3:9]-x[:,1:7]
        residual=t.cat([innovation,shift],1)
        a=self.obs(t.cat([m,z,err,(residual*12.).asinh()],1)).float()
        values,gates,mechanics=t.split(a,[2*m.size(1),2*m.size(1),2],1)
        before=t.cat([m,z],1)
        written=before+valid*gates.sigmoid()*(values.tanh()-before)
        m,z=written.chunk(2,1)
        # Absorb the share already supplied by the new physical explanation, never reverse the correction.
        diff=t.cat([shift[:,:2],shift[:,3:4],t.zeros_like(shift[:,:1])],1)
        if self.mode!='carry':
            overlap=t.sign(err)*t.minimum(err.abs(),t.relu(diff*t.sign(err)))
            err=err-valid*overlap
        # Visible motor state can be corrected using the packet, not the unobserved load state.
        motor=err[:,:2]+valid*mechanics.sigmoid()*(o[:,:2]-o[:,3:5]-err[:,:2])
        return m,z,t.cat([motor,err[:,2:]],1)
    def scan(self,state,x,obs=None,cuts=()):
        snapshots=[];values=[];events=self.input(x)
        for i,(event,inp)in enumerate(zip(events.unbind(1),x.unbind(1))):
            state,y=self.advance(state,inp,event)
            values.append(y)
            if obs is not None:state=self.observe(state,inp,y,obs[:,i])
            if i+1 in cuts:snapshots.append(state)
        return state,t.stack(values,1),snapshots
    def forecast(self,state,plan):
        n,b,l,_=plan.shape
        copies=tuple(replicate(x,b)for x in state)
        _,y,_=self.scan(copies,plan.reshape(n*b,l,-1))
        return y.reshape(n,b,l,6)
    def forward(self,c,x,o,plan):
        _,y,cuts=self.scan(self.initial(c),x,o,OFFSETS)
        states=tuple(t.stack(items,1).flatten(0,1)for items in zip(*cuts))
        future=self.forecast(states,plan.flatten(0,1))
        return y,future.reshape(len(x),len(OFFSETS),4,10,6)

class GRU(nn.Module):
    """Ordinary two-layer GRU. Prediction uses the preceding measurement, never the current packet."""
    def __init__(self,w):
        super().__init__();self.mode='gru'
        self.seed=nn.Linear(10,2*w)
        self.encoder=nn.Linear(25,w)
        self.first=nn.GRU(w,w,batch_first=True)
        self.second=nn.GRU(w,w,batch_first=True)
        self.output=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,6))
        zero(self.output[-1])
    def initial(self,c):
        return (*self.seed(c).float().tanh().chunk(2,1),c.new_zeros(len(c),10))
    def scan(self,state,x,obs=None,cuts=()):
        a,b,last=state
        if obs is None:obs=x.new_zeros(len(x),x.size(1),10)
        prev=t.cat([last[:,None],obs[:,:-1]],1)
        embedding=self.encoder(t.cat([x,prev],-1))
        h=self.first(embedding,a[None].contiguous())[0]
        z=self.second(h,b[None].contiguous())[0]
        states=lambda i:(h[:,i],z[:,i],obs[:,i])
        return states(-1),x[...,1:7]+self.output(z).float(),[states(k-1)for k in cuts]
    forecast=ABC.forecast
    forward=ABC.forward

@lru_cache(None)
def width(mode,level):
    with t.device('meta'):
        def diff(k):return params(GRU(k*8)if mode=='gru'else ABC(k*8,mode))-TARGET[level]
        lo,hi=1,100
        while lo+1<hi:
            mid=(lo+hi)//2
            if diff(mid)<0:lo=mid
            else:hi=mid
        return 8*min([lo,hi],key=lambda k:abs(diff(k)))
def model(mode,level):
    assert mode in MODES
    w=width(mode,level)
    return GRU(w)if mode=='gru'else ABC(w,mode)
def effect(y):return (y[...,1:,:,3]-y[...,:1,:,3])*80.
def rms(e):return (e.square().mean((-1,-2))+.0001).sqrt()
def loss(mode,pred,forecast,target,one,ref):
    # C: actions in one world and the action effect across twin mechanisms.
    d=forecast-target
    motion=effect(d)
    pair=motion[1::2]-motion[::2]
    action=rms(motion);cross=rms(pair)
    excess=t.relu(action-rms(effect(ref-target)))
    step=(pred-one).abs().mean()
    absolute=d[...,3].abs().mean()*80.
    cost=action.mean()+.3*absolute+1.1*d.abs().mean()+1.4*step+.16*excess.mean()+(.0 if mode=='nopair'else .26)*cross.mean()
    return cost,t.stack([cost.detach(),action.mean().detach(),cross.mean().detach(),step.detach()])
