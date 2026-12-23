"""P1S joint causal observer, electromechanical transition and pairwise decision readout.
All prediction paths consume one and the same transition. Teacher data never enter this module.
"""
from functools import lru_cache
import torch as t
from torch import nn
import torch.nn.functional as F
from p1s_ident import OFFSETS

MODES=('abc','gru','flat','untyped','noaux','detach','unpaired','noquiet','rigid','nosense','direct')
TARGETS=(1000000,2650000,6000000)
D=24
def count(m):return sum(p.numel()for p in m.parameters())
def tile(x,b):
    return x[:,None].expand(-1,b,-1).reshape(-1,x.shape[-1])
def zero(m):
    nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
def outcomes(y):
    # Physical units: mrad, ampere, ampere, N m, N m. Last axes: action, time, channel.
    q=y[...,3]*80.;i=y[...,5]*1.7;s=y[...,4]*1.5
    rms=lambda x:(x.square().mean(-1)+1.e-12).sqrt()
    return t.stack([rms(q),i.abs().amax(-1),rms(i),s.abs().amax(-1),rms(s)],-1)
def contrasts(y):
    z=outcomes(y)
    d=z-z[...,:1,:]
    return t.cat([-d[...,:1],d[...,1:]],-1)

class Consequence(nn.Module):
    """C estimates benefit, four burden differences, adverse tails and joint violation.
    It compares each candidate only to the same fixed baseline. No set pooling.
    """
    def __init__(self):
        super().__init__()
        self.event=nn.Sequential(nn.Linear(21+6+D,64),nn.SiLU(),nn.Linear(64,40),nn.SiLU())
        self.temporal=nn.Sequential(nn.Linear(400,96),nn.SiLU(),nn.LayerNorm(96))
        self.risk=nn.Sequential(nn.Linear(96*3+10+4,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,12))
        self.register_buffer('unit',t.tensor([8.,.32,.20,.23,.14]))
        zero(self.risk[-1])
    def forward(self,plan,y,latent):
        z=self.temporal(self.event(t.cat([plan,y,latent],-1)).flatten(-2)).float()
        first=z[...,:1,:].expand_as(z)
        base=contrasts(y)/self.unit
        summary=outcomes(y)/self.unit
        s0=summary[...,:1,:].expand_as(summary)
        delta=plan[...,0]-plan[...,:1,:,0]
        wave=t.stack([delta.mean(-1),delta.amax(-1),delta.amin(-1),delta.abs().mean(-1)],-1)
        a=self.risk(t.cat([z,first,z-first,base,s0,wave],-1)).float()
        # A physically identical candidate has zero deltas and no marginal uncertainty.
        scale=(10.*wave[...,3:]).tanh()
        center=base+scale*a[...,:5]
        # Lower tail for gain, upper tail for each burden, normalized units.
        spread=F.softplus(a[...,5:10]-1.)*scale
        return t.cat([center,spread,a[...,10:]],-1)

class Shared(nn.Module):
    def forecast(self,state,plan):
        n,b,h,p=plan.shape
        expanded=tuple(tile(a,b)for a in state)
        _,y,trace,_,_=self.scan(expanded,plan.reshape(n*b,h,p))
        z=y.reshape(n,b,h,6)
        hidden=trace.reshape(n,b,h,D)
        # detach isolates whether the consequence loss helps the dynamics or merely the readout.
        det=self.mode=='detach'
        risk=self.c(plan,z.detach()if det else z,hidden.detach()if det else hidden)
        return z,risk
    def forward(self,c,x,o,f):
        _,prior,_,confidence,states=self.scan(self.initial(c),x,o,OFFSETS)
        stacked=tuple(t.stack(v,1).flatten(0,1)for v in zip(*states))
        y,r=self.forecast(stacked,f.flatten(0,1))
        return prior,y.unflatten(0,(len(x),len(OFFSETS))),r.unflatten(0,(len(x),len(OFFSETS))),confidence

class EvidenceCell(Shared):
    """Physical directions J, friction, transmission, strain each have separate write access.
    A and B share the residual state and the same rolling reference during fitting and use.
    """
    def __init__(self,w,mode):
        super().__init__()
        assert w%4==0
        self.mode=mode;self.w=w
        self.seed=nn.Sequential(nn.Linear(10,w),nn.SiLU(),nn.Linear(w,2*w))
        self.init_prior=nn.Parameter(t.tensor([-4.,-4.,-4.]))
        self.drive=nn.Sequential(nn.Linear(21,w),nn.SiLU(),nn.Linear(w,11*w//4))
        self.exchange=nn.Linear(2*w+7,11*w//4,bias=False)
        self.port=nn.Sequential(nn.Linear(2*w+25,w),nn.SiLU(),nn.Linear(w,10+D))
        self.signal=nn.Sequential(nn.Linear(44,w),nn.SiLU(),nn.Linear(w,2*w))
        self.write=nn.Sequential(nn.Linear(4*w+16,2*w),nn.SiLU(),nn.Linear(2*w,4*w+10))
        self.c=Consequence()
        # Only the physical output is zero at initialization; keep a trainable risk representation.
        with t.no_grad():
            self.port[-1].weight[:10].zero_();self.port[-1].bias[:10].zero_()
    def initial(self,c):
        m,z=self.seed(c).float().tanh().chunk(2,1)
        return m,z,c.new_zeros(len(c),4),self.init_prior[None].expand(len(c),-1),c[:,0:1]
    @staticmethod
    def reference(x,confidence):
        return x[:,1:7]+confidence*(x[:,7:13]-x[:,1:7])
    def advance(self,state,x,inp):
        m,z,err,logits,j0=state
        conf=logits.sigmoid()
        p=conf[:,:1]
        ref=self.reference(x,p)
        h=self.w//4
        a,b,mem,ret,exchange=t.split((inp+self.exchange(t.cat([m,z,err,conf],1))).float(),[self.w,h,h,self.w,h],1)
        # The first three banks of m only change with a measurement, even on a long forecast.
        fast=z+(.025+.91*ret.sigmoid())*(a.tanh()-z)
        quiet=(1.+(x[:,:1]/.045).square()+(ref[:,1:2]/.045).square()).reciprocal()
        if self.mode!='noquiet':fast=fast*(1.-.33*quiet)
        flex=m[:,-self.w//4:]
        flex=flex+(.03+.76*mem.sigmoid())*(b.tanh()-flex)
        flux=.39*exchange.sigmoid()*(flex-fast[:,-self.w//4:])
        flex=flex-flux
        if self.mode!='noquiet':flex=flex*(1.-.22*quiet)
        slow=t.cat([m[:,:3*self.w//4],flex],1)
        z=t.cat([fast[:,:3*self.w//4],fast[:,-self.w//4:]+flux],1)
        out=self.port(t.cat([slow,z,x,err],1)).float()
        motor,load,gap,k,bias,damp,packet,current,terminal,scale=out[:,:10].split(1,1)
        ao,vo,qo,wo=err.split(1,1)
        ao=ao*.08;vo=vo*3.;qo=qo*.08;wo=wo*3.
        dt=.02
        j_nom=.003+.0085*(j0+1.)
        j=((1.-p)*j_nom+p*(.011+.009*x[:,19:20]))*(1.+.35*scale.tanh())
        # Error in the two displacements, solved implicitly with an equal-and-opposite transfer.
        am=.00145/dt**2+.13/dt+19.;al=j/dt**2+.055/dt
        dm=(.00145/dt*vo-19.*ao+1.75*motor.tanh())/am
        dl=(j/dt*wo+.75*load.tanh())/al
        stiffness=6.+171.*k.sigmoid()
        imp=stiffness+(.025+.6*damp.sigmoid())/dt
        transfer=(stiffness*(ao-qo-.013*gap.tanh())+imp*(dm-dl)+.55*bias.tanh())/(1.+imp*(1./am+1./al))
        da=dm-transfer/am
        dq=dl+transfer/al
        decay=1.-.30*quiet if self.mode!='noquiet'else 1.
        aa=(ao+da)*decay/.08;qq=(qo+dq)*decay/.08
        vv=da*decay/(dt*3.);ww=dq*decay/(dt*3.)
        next_err=t.cat([aa,vv,qq,ww],1)
        # The force moment in a time step differs from the sampled terminal shaft torque.
        delta=t.cat([aa,vv,packet.tanh(),qq,transfer/1.5+.38*terminal.tanh(),current.tanh()],1)
        return (slow,z,next_err,logits,j0),ref+delta,out[:,10:]
    def observe(self,state,x,y,o,encoded):
        if self.mode=='nosense':return state
        m,z,err,logits,j0=state
        mask=o[:,11:12]
        incoming=o[:,:3]-y[:,:3]
        physical=o[:,:3]-x[:,1:4]
        shift=o[:,3:9]-x[:,7:13]
        flags=logits.sigmoid()
        token=t.cat([m,z,encoded,(12.*incoming).asinh(),(12.*physical).asinh(),(shift*9.).asinh(),flags,j0],1)
        v=self.write(token).float()
        cand,gates,more=t.split(v,[2*self.w,2*self.w,10],1)
        # Each direction is gated by conditional observability, computed without an oracle label.
        info=o[:,12:].reshape(-1,8,4)[:,:,0]
        quality=t.stack([info[:,0],info[:,1],info[:,2:4].amax(1),info[:,4:6].amax(1)],1)
        if self.mode in ('flat','untyped'):quality=t.ones_like(quality)
        rates=quality*(.12+.88*more[:,:4].sigmoid())
        if self.mode=='rigid':rates=t.zeros_like(rates)
        alpha=(rates*mask)[:,:,None]
        slow_update=gates[:,:self.w].sigmoid()*(cand[:,:self.w].tanh()-m)
        updated=m+(alpha*slow_update.reshape(-1,4,self.w//4)).flatten(1)
        # A calibrated prior drifts only when a supported innovation is observed.
        new_logits=logits+rates[:,:3]*mask*(10.*more[:,4:7].tanh()-logits)
        p=new_logits[:,:1].sigmoid()
        # Reference movement cannot be credited a second time to the physical error coordinates.
        newref=x[:,1:7]+p*(o[:,3:9]-x[:,1:7])
        moved=newref-self.reference(x,flags[:,:1])
        displacement=t.cat([moved[:,:2],moved[:,3:4],t.zeros_like(p)],1)
        explained=t.sign(err)*t.minimum(err.abs(),t.relu(t.sign(err)*displacement))
        corrected=err-mask*explained
        current=corrected[:,:2]+mask*more[:,7:9].sigmoid()*(o[:,:2]-newref[:,:2]-corrected[:,:2])
        motor=t.cat([current,corrected[:,2:]],1)
        refresh=(.15+.85*more[:,9:10].sigmoid())*mask
        fast=z+refresh*gates[:,self.w:].sigmoid()*(cand[:,self.w:].tanh()-z)
        return updated,fast,motor,new_logits,j0
    def scan(self,state,x,o=None,cuts=()):
        # No candidate index, rollout horizon or teacher channel is sent to advance.
        drive=self.drive(x)
        if o is not None:
            if self.mode=='flat':o=t.cat([o[:,:,:12],t.zeros_like(o[:,:,12:])],2)
            encoding=self.signal(o)
        ys=[];traces=[];belief=[];anchors=[]
        for i,cmd in enumerate(x.unbind(1)):
            state,y,z=self.advance(state,cmd,drive[:,i])
            ys.append(y);traces.append(z);belief.append(state[3])
            if o is not None:state=self.observe(state,cmd,y,o[:,i],encoding[:,i])
            if i+1 in cuts:anchors.append(state)
        return state,t.stack(ys,1),t.stack(traces,1),t.stack(belief,1),anchors

class Control(Shared):
    """Two ordinary GRU layers plus the same C, training targets and identifiability features."""
    def __init__(self,w,mode):
        super().__init__();self.mode=mode
        self.seed=nn.Linear(10,2*w)
        self.enc=nn.Linear(65,w)
        self.first=nn.GRU(w,w,batch_first=True)
        self.second=nn.GRU(w,w,batch_first=True)
        self.effect=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,6+D))
        self.cause=nn.Linear(w,3)
        self.c=Consequence()
        with t.no_grad():
            self.effect[-1].weight[:6].zero_();self.effect[-1].bias[:6].zero_()
            self.cause.bias.fill_(-4.)
    def initial(self,c):
        return (*self.seed(c).float().tanh().chunk(2,1),c.new_zeros(len(c),44))
    def scan(self,state,x,o=None,cuts=()):
        a,b,last=state
        if o is None:o=x.new_zeros(len(x),len(x[0]),44)
        obs=t.cat([last[:,None],o[:,:-1]],1)
        if self.mode=='direct':obs=t.cat([obs[:,:,:12],t.zeros_like(obs[:,:,12:])],2)
        z=self.enc(t.cat([x,obs],2))
        y=self.first(z,a[None].contiguous())[0]
        hidden=self.second(y,b[None].contiguous())[0]
        out=self.effect(hidden).float();logit=self.cause(hidden).float()
        ref=x[:,:,1:7]+logit[:,:,:1].sigmoid()*(x[:,:,7:13]-x[:,:,1:7])
        def after(i):return (y[:,i],hidden[:,i],o[:,i])
        return after(-1),ref+out[:,:,:6],out[:,:,6:],logit,[after(k-1)for k in cuts]
def build(mode,w):
    assert mode in MODES
    return Control(w,mode)if mode in ('gru','direct')else EvidenceCell(w,mode)
@lru_cache(None)
def width(mode,level):
    with t.device('meta'):
        def cost(n):return count(build(mode,n*8))-TARGETS[level]
        a,b=2,160
        while a+1<b:
            mid=(a+b)//2
            if cost(mid)<0:a=mid
            else:b=mid
        return 8*min((a,b),key=lambda k:abs(cost(k)))
def model(mode,level):return build(mode,width(mode,level))
