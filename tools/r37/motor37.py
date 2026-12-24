"""R37: per-hypothesis implicit electromechanical correction with anchored state transport.

The grey-box packet, transmission and load are integrated first. Neural corrections
are *increments relative to that same path*, not a second absolute plant. State,
weight and friction memory are copied before trying an action or feedback law.
"""
from functools import lru_cache
import torch as t
from torch import nn

from base37 import SCALE
from p1t_evidence import FEATURES, PRIOR

MODES=('port','free','nomemory','nochart','single','hard','noevidence','unpaired',
       'nocost','gru37','direct37','nosensor')
N=8
DT=.02
FAST=48
LOCAL=48


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


def count(m):
    return sum(z.numel() for z in m.parameters())


def copies(state,a):
    return tuple(x.repeat_interleave(a,0) for x in state)


def standardize(f):
    return f[...,:1].expand(*f.shape[:-1],N),f[...,1:].unflatten(-1,(N,6))


def weighted(w,rows):
    return (rows*w[...,None]).sum(-2)


class Port(nn.Module):
    """A receives completed blocks, B advances each packet. No label enters this class."""
    separate=True

    def __init__(self,mode,width):
        super().__init__()
        self.mode=mode
        self.width=width
        self.register_buffer('units',t.tensor([8.,.32,.20,.23,.14]))
        self.register_buffer('prior',t.tensor(PRIOR).log())
        self.init=mlp(18,width,width+N*(LOCAL+FAST))
        # Error coordinates: da,dv,dq,dw,drive correction, fast and slow slip, previous q.
        self.mechanics=mlp(LOCAL+FAST+8+7,144,2*FAST+16)
        self.correct=mlp(FAST+8+6+3+3,112,2*FAST+4)
        self.evidence=mlp(LOCAL+FAST+8+FEATURES+8+1,128,64)
        self.global_read=nn.Sequential(nn.Linear(width+N*64+18,width),nn.SiLU(),
                                       nn.Linear(width,width),nn.SiLU(),
                                       nn.Linear(width,width*2))
        self.distribute=nn.Linear(width,LOCAL*N)
        self.commit=mlp(64+LOCAL*2+FEATURES,160,LOCAL*2+4)
        # Start close to each grey-box path. The constitutive law learns in physical units.
        with t.no_grad():
            self.mechanics[-1].weight[-16:]*=.08
            self.mechanics[-1].bias[-16:].zero_()
            self.commit[-1].weight[-4:]*=.08
            self.commit[-1].bias[-4:].zero_()

    def initial(self,c):
        n=len(c)
        g,h=self.init(c).float().tanh().split((self.width,N*(LOCAL+FAST)),-1)
        s,h=h.view(n,N,-1).split((LOCAL,FAST),-1)
        e=c.new_zeros(n,N,8)
        odds=self.prior[None].expand(n,-1)
        # Context[0] is the initial normalized estimate, never the hidden teacher inertia.
        j=(.003+.00925*(1+c[:,0:1])).expand(n,N)
        return g,s,h,e,odds,j,c

    def forecast_weights(self,state):
        if self.mode=='single':
            w=t.zeros_like(state[4])
            w[:,0]=1.
            return w
        return state[4].softmax(-1)

    def advance_worlds(self,state,cmd,r):
        g,s,h,e,odds,J,c=state
        local=t.cat((s,h,e,cmd.expand(-1,N)[...,None],r),-1)
        force=self.mechanics(local).float()
        hnew,rate,raw=force.split((FAST,FAST,16),-1)
        h=h+rate.sigmoid()*(hnew.tanh()-h)
        a,v,q,w,di,z1,z2,old_q=e.unbind(-1)
        motor,load,bias,K,B,pre,am,ex,dr,fr1,fr2,lam1,lam2,cap,delay,sv=raw.unbind(-1)
        # The bristle states respond to relative travel as well as time at rest.
        travel=.08*(r[...,3]-old_q)+.02*3.*w
        slip=travel.abs()
        def bristle(z,length,rate):
            speed=slip/length
            relax=DT*rate/(1.+100.*(travel/DT).square())
            decay=(-(speed+relax)).exp()
            target=travel/(slip+length*relax+1.e-7)
            return z*decay+(1.-decay)*target
        z1=bristle(z1,.012,.08+7.5*lam1.sigmoid())
        z2=bristle(z2,.043,.005+1.5*lam2.sigmoid())
        if self.mode=='nomemory':
            z1,z2=z1*0.,z2*0.
        # State-space error in SI units relative to each evolving physical explanation.
        a,v,q,w=.08*a,3.*v,.08*q,3.*w
        j=J*(1.+.48*am.tanh())
        current=di+(motor.tanh()-di)*(.25+.74*delay.sigmoid())
        # Command-driven current changes both torque and the future electrical output.
        avg=1.7*(.5*(current+di)+.38*dr.tanh())
        friction=.21*(fr1.tanh()*z1+fr2.tanh()*z2)
        damping=.017+.14*sv.sigmoid()
        dm=.00145/(DT*DT)+.155/DT+18.
        dl=j/(DT*DT)+damping/DT
        free_m=(.00145*v/DT+.60*avg-18.*a)/dm
        free_l=(j*w/DT+.86*load.tanh()-friction-.85*q)/dl
        stiffness=5.+178.*K.sigmoid()
        coupling=stiffness+(.02+.53*B.sigmoid())/DT
        elastic=stiffness*(a-q-.011*bias.tanh())+.46*pre.tanh()
        shaft=(elastic+coupling*(free_m-free_l))/(1.+coupling*(1./dm+1./dl))
        if self.mode=='free':
            # Same decoder size but no equal-and-opposite force transmission.
            da,dq=free_m,free_l
        else:
            da,dq=free_m-shaft/dm,free_l+shaft/dl
        va,vl=da/DT,dq/DT
        next_e=t.stack(((a+da)/.08,va/3.,(q+dq)/.08,vl/3.,current,z1,z2,r[...,3]),-1)
        # Observation at the shifted source time, end current and end shaft are distinct.
        end_current=current-.23*cap.tanh()*va
        packet_current=current+.37*ex.tanh()
        inc=t.stack((next_e[...,0],next_e[...,1],packet_current,next_e[...,2],
                     shaft/1.5,end_current),-1)
        return (g,s,h,next_e,odds,J,c),r+inc

    def receive(self,state,actual,y):
        if self.mode=='nosensor':
            return state
        g,s,h,e,odds,j,c=state
        observed=actual[:,None].expand(-1,N,-1)
        residual=observed-y[...,:3]
        inp=t.cat((h,e,y,observed,(12.*residual).asinh()),-1)
        p,r,v=self.correct(inp).float().split((FAST,FAST,4),-1)
        h=h+r.sigmoid()*(p.tanh()-h)
        gain=v.sigmoid()
        a=e[...,:2]+gain[...,:2]*residual[...,:2]
        current=e[...,4:5]+gain[...,2:3]*residual[...,2:3]
        # Learned cross-axis displacement uses an observation already received.
        q=e[...,2:3]+gain[...,3:]*(.25*residual[...,:1])
        e=t.cat((a,q,e[...,3:4],current,e[...,5:]),-1)
        return g,s,h,e,odds,j,c

    def update(self,state,evidence,taps):
        g,s,h,e,odds,j,c=state
        if self.mode=='noevidence':
            evidence=evidence*0.
        if self.mode=='single':
            evidence=evidence*0.
            taps=taps[:,:1].expand_as(taps)
        x=self.evidence(t.cat((s,h,e,evidence,taps,odds[...,None]*.2),-1)).float()
        proposal,rate=self.global_read(t.cat((g,x.flatten(1),c),1)).float().chunk(2,-1)
        g=g+rate.sigmoid()*(proposal.tanh()-g)
        shared=self.distribute(g).float().unflatten(-1,(N,LOCAL))
        raw=self.commit(t.cat((s,shared,x,evidence),-1)).float()
        goal,update,control=raw.split((LOCAL,LOCAL,4),-1)
        trust,likelihood,move,transport=control.unbind(-1)
        access=trust.sigmoid()
        if self.mode=='hard':
            access=access*evidence[...,0]
        s=s+(update.sigmoid()*access[...,None])*(goal.tanh()-s)
        odds=odds+access*(self.prior[None]+3.*evidence[...,15]+5.*likelihood.tanh()-odds)
        base=.003+.00925*(1+c[:,:1])
        j=base+.0085*evidence[...,4]
        # Shift the error coordinates once. Corrected measured positions and
        # velocities must be continuous when the physical reference changes.
        if self.mode!='nochart':
            shifted=e[...,:4]-(taps[...,4:]-taps[...,:4])
            beta=transport.sigmoid()*move.sigmoid()*access
            e=t.cat((shifted[...,:2],shifted[...,2:]*(1.-beta[...,None]),e[...,4:7],taps[...,6:7]),-1)
        return g,s,h,e,odds,j,c

    def scan(self,c,x,rx,information,coords):
        state=self.initial(c)
        cmd,physical=standardize(x)
        if self.mode=='single':
            physical=physical[:,:,:1].expand_as(physical)
        prior=[]
        for i in range(x.shape[1]):
            state,y=self.advance_worlds(state,cmd[:,i],physical[:,i])
            prior.append(weighted(self.forecast_weights(state),y))
            state=self.receive(state,rx[:,i],y)
            if i%8==7:
                state=self.update(state,information[:,i//8],coords[:,i//8])
        return state,t.stack(prior,1)

    def read(self,*args):
        return self.scan(*args)[0]

    def scenarios(self,state,f):
        n,k,steps,_=f.shape
        state=copies(state,k)
        u,ref=standardize(f.flatten(0,1))
        if self.mode=='single':
            ref=ref[:,:,:1].expand_as(ref)
        values=[]
        for j in range(steps):
            state,y=self.advance_worlds(state,u[:,j],ref[:,j])
            values.append(y)
        return t.stack(values,1).unflatten(0,(n,k))

    def roll_open(self,state,f):
        seq=self.scenarios(state,f)
        return (seq*self.forecast_weights(state)[:,None,None,:,None]).sum(-2)

    def forward(self,c,x,rx,information,coords,f):
        state,prior=self.scan(c,x,rx,information,coords)
        v=self.scenarios(state,f)
        mass=self.forecast_weights(state)
        out=(v*mass[:,None,None,:,None]).sum(-2)
        return prior,out,v,mass

# Matched-information baselines. At t the input contains the measurement at t-1,
# including a completed block's diagnostic fields only when already available.
from torch.nn import functional as F
from p1t_net import combine


class History(nn.Module):
    separate=False

    def __init__(self,mode,w):
        super().__init__()
        self.mode=mode
        self.register_buffer('units',t.tensor([8.,.32,.20,.23,.14]))
        self.project=nn.Linear(49+21+4+8*(FEATURES+8),w)
        self.decode=mlp(w,w,6)
        self.register_buffer('prior',t.tensor(PRIOR))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def embed(self,x,previous,mass):
        r=combine(x,mass)
        return self.project(t.cat((x,r,previous),-1)),r[...,7:13]

    def start(self,c,x,rx,e,taps):
        signals=t.cat((e.flatten(-2),taps.flatten(-2)),-1)
        updates=F.pad(signals[:,:,None],(0,0,7,0)).flatten(1,2)
        updates=F.pad(updates,(0,0,0,x.shape[1]-updates.shape[1]))
        events=t.cat([rx,t.ones_like(rx[...,:1]),updates],-1)
        weights=t.cat([self.prior[None,None].expand(len(x),1,-1),e[:,:,:,16]],1)
        prev=F.pad(events[:,:-1],(0,0,1,0))
        inp,ref=self.embed(x,prev,weights.repeat_interleave(8,1)[:,:x.shape[1]])
        return inp,ref,events[:,-1],weights[:,-1]

    def future(self,state,x):
        prior,mass=state[-2:]
        return self.embed(x,F.pad(prior[:,None],(0,0,0,x.shape[1]-1)),
                          mass[:,None].expand(-1,x.shape[1],-1))

    def advance_worlds(self,state,u,ref):
        feat=t.cat((u,ref.flatten(1)),1)
        return self.resume(state,feat[:,None])

    def roll_open(self,state,f):
        n,k=f.shape[:2]
        return self.resume(copies(state,k),f.flatten(0,1))[1].unflatten(0,(n,k))

    def forward(self,c,x,rx,e,coords,f):
        state,prior=self.scan(c,x,rx,e,coords)
        out=self.roll_open(state,f)
        return prior,out,out.unsqueeze(-2),out.new_ones((len(x),1))

    def read(self,*args):
        return self.scan(*args)[0]


class Recurrent(History):
    def __init__(self,w=456):
        super().__init__('gru37',w)
        self.seed=nn.Linear(18,2*w)
        self.layers=nn.GRU(w,w,num_layers=2,batch_first=True)

    def scan(self,c,x,rx,e,coords):
        inp,ref,notice,mass=self.start(c,x,rx,e,coords)
        h=self.seed(c).tanh().view(len(c),2,-1)
        z,h=self.layers(inp,h.transpose(0,1).contiguous())
        return (h.transpose(0,1),notice,mass),ref+self.decode(z).float()

    def resume(self,state,x):
        inp,ref=self.future(state,x)
        z,h=self.layers(inp,state[0].transpose(0,1).contiguous())
        return (h.transpose(0,1),state[1]*0.,state[2]),ref+self.decode(z).float()


class AttentionBlock(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,3*w))
        self.out=nn.Linear(w,w)
        self.ff=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,3*w),nn.GELU(),nn.Linear(w*3,w))

    def forward(self,x,memory=None):
        n,l,w=x.shape
        a=self.query(x).view(n,l,3,8,w//8).transpose(1,3)
        q,k,v=a.unbind(2)
        mask=None
        if memory is not None:
            k=t.cat((memory[0],k),2)
            v=t.cat((memory[1],v),2)
            if l>1:
                mask=t.ones((l,k.size(2)),device=x.device,dtype=t.bool).tril(k.size(2)-l)
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=memory is None)
        x=x+self.out(z.transpose(1,2).reshape(n,l,w))
        return x+self.ff(x),k,v


class Attention(History):
    def __init__(self,w=256):
        super().__init__('direct37',w)
        self.seed=nn.Linear(18,w)
        self.layers=nn.ModuleList([AttentionBlock(w) for _ in range(4)])
        self.norm=nn.LayerNorm(w)
        phase=t.arange(1024)[:,None]*t.exp(-9.21*t.arange(0,w,2)/w)
        self.register_buffer('clock',t.cat([phase.sin(),phase.cos()],1))

    def stack(self,inp,ctx,old=None):
        offset=0 if old is None else old[0].shape[2]
        x=inp+ctx[:,None]+self.clock[None,offset:offset+inp.size(1)]
        memory=[]
        for j,layer in enumerate(self.layers):
            x,k,v=layer(x,None if old is None else old[2*j:2*j+2])
            memory.extend((k,v))
        return self.decode(self.norm(x)).float(),memory

    def scan(self,c,x,rx,e,coords):
        inp,ref,notice,mass=self.start(c,x,rx,e,coords)
        ctx=self.seed(c)
        out,cache=self.stack(inp,ctx)
        return (*cache,ctx,notice,mass),ref+out

    def resume(self,state,x):
        inp,ref=self.future(state,x)
        out,cache=self.stack(inp,state[-3],state)
        return (*cache,state[-3],state[-2]*0.,state[-1]),ref+out


def build(mode,dim=576):
    if mode=='gru37':
        return Recurrent()
    if mode=='direct37':
        return Attention()
    if mode not in MODES:
        raise ValueError(mode)
    return Port(mode,dim)
