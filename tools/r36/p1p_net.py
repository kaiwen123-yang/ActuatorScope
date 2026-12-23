"""P1P learned error dynamics. No independent model scores inside the joint transition."""
from functools import lru_cache
import math
import torch as t
from torch import nn
import p1l as old
LEVEL=(1000000,3000000,10000000)
MODES=('port','gru','attention','legacy','nohold','norest','unbounded','unpaired','free','point')
def duplicate(x,a):return x[:,None].expand(-1,a,-1).reshape(-1,x.size(1))
def lag(x,d):return t.cat((t.zeros_like(x[:,:d]),x[:,:-d]),1)
def zeros(layer):
    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

class Ports(nn.Module):
    """Allocate innovation to persistent impedance and transient signed strain.
    The error dynamics are advanced jointly; no future sensor measurement is consumed.
    """
    def __init__(self,w,mode):
        super().__init__()
        self.mode=mode
        self.enc=nn.Sequential(nn.Linear(14+4*10,w),nn.SiLU(),nn.Linear(w,2*w),nn.SiLU())
        self.event=nn.Linear(2*w,4*w)
        self.register_buffer('decay',t.linspace(-3.,1.,w))
        self.map=nn.Sequential(nn.Linear(4*w+26,3*w),nn.SiLU(),nn.Linear(3*w,2*w),nn.SiLU())
        self.state=nn.Linear(2*w,w+35)
        # One joint constitutive law. Compute the history-dependent part in parallel.
        self.driver=nn.Sequential(nn.Linear(w+7*4+2,2*w),nn.SiLU(),nn.Linear(2*w,w),nn.SiLU())
        self.cell=nn.Sequential(nn.Linear(w+32+4+7,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,75))
        zeros(self.cell[-1])
    def start(self,x,c):
        if self.mode=='nohold':x=t.cat([x[...,:10],t.zeros_like(x[...,10:])],2)
        # Instantaneous discrepancy, trend, and delayed changes (in units of 20 ms).
        event=t.cat([x[...,:4],x[...,7:13]],2)
        offsets=[event-lag(event,k)for k in (1,2,4,8)]
        e=self.enc(t.cat([x,*offsets],2))
        v,g,rel,change=self.event(e).float().chunk(4,-1)
        stop=(1.+(x[:,:,0:1]/.028).square()+(x[:,:,2:3]/.05).square()).reciprocal()
        # Half the carriers are slow identification evidence. The other half lose strain at rest.
        dissipation=.005+.38*(rel+self.decay).sigmoid()
        quiet=stop*(.08+.38*rel.sigmoid())
        if self.mode=='norest':quiet=quiet*0
        release=dissipation+t.cat([quiet[:,:,:quiet.size(-1)//2]*0,quiet[:,:,quiet.size(-1)//2:]],2)
        long=(release.cumsum(1)-release.sum(1,keepdim=True)).exp()*g.sigmoid()
        mass=long.sum(1)
        active=(long*v.tanh()).sum(1)/((1.+mass).sqrt())
        # A delayed prediction mismatch can update the current state without changing past evidence.
        alarm=x[:,:,13:14]*x[:,:,10:13].abs().mean(-1,keepdim=True)
        shock=alarm*change.sigmoid()
        seen=(shock.cumsum(1)-shock.sum(1,keepdim=True)).exp()*shock
        burst=(seen*v.tanh()).sum(1)/(1.+seen.sum(1))
        # Compare the last 4 events with the preceding history in carrier space.
        shift=v[:,-4:].mean(1)-v[:,:-4].mean(1)
        h=self.map(t.cat([active,burst,shift,v[:,-1],c,x[:,-1]],-1))
        state=self.state(h).float()
        key,z,logj,damping,trust=t.split(state,[state.size(1)-35,32,1,1,1],1)
        j=.0025+.022*logj.sigmoid()
        # Scale factor from robust retrospective cost. Exactly zero when the physical replay agrees.
        cost=c[:,9:10].expm1()
        support=(cost/(cost+.20)).clamp(0,1)
        if self.mode=='unbounded':support=t.ones_like(support)
        return key,z.tanh(),j,damping,trust,support,x[:,-1,:1]
    def evolve(self,initial,f):
        n,a,steps,_=f.shape
        h,z,j,d,trust,support,oldcmd=[duplicate(a0,a)for a0 in initial]
        plan=f.reshape(n*a,steps,7)
        delta=plan[:,:,:1]-t.cat([oldcmd[:,None],plan[:,:-1,:1]],1)
        # Causal forcing history including positions, shaft effort and electrical response.
        basis=t.cat([plan,lag(plan,1),lag(plan,2),lag(plan,4),delta,delta.cumsum(1)],2)
        forcing=self.driver(t.cat([h[:,None].expand(-1,steps,-1),basis],-1))
        ang=t.zeros_like(j);vel=ang;q=ang;w=ang
        result=[]
        dt=.02;am=.00145/dt**2+19.+.13/dt
        al=j/dt**2+(.03+.14*d.sigmoid())/dt
        for packet,condition in zip(plan.unbind(1),forcing.unbind(1)):
            y=self.cell(t.cat([condition,z,ang/.025,vel/1.2,q/.025,w/1.2,packet],1)).float()
            drive,grip,slip,gap,k,r,source,current,budget,plastic,untied=y[:,:11].split(1,1)
            write,rate=y[:,11:].chunk(2,1)
            # Exact nominal recovery when the evidence budget is zero.
            confidence=(trust+budget-.4).sigmoid()*support
            if self.mode=='unbounded':confidence=t.ones_like(confidence)
            motor=(.00145/dt*vel-19*ang+confidence*.94*drive.tanh())/am
            load=(j/dt*w+confidence*.44*slip.tanh())/al
            stiffness=6.+180.*k.sigmoid()
            imp=stiffness+(.02+.64*r.sigmoid())/dt
            shear=(stiffness*(ang-q-.011*confidence*gap.tanh())+
                   imp*(motor-load)+.45*confidence*grip.tanh())/(1.+imp*(1./am+1./al))
            reaction=shear if self.mode!='free'else confidence*untied.tanh()
            da=motor-shear/am
            dq=load+reaction/al
            ang=ang+da;q=q+dq;vel=da/dt;w=dq/dt
            # Branch motion, rather than a measured future, writes the next strain state.
            move=(da-dq)/.012
            forget=.015+.90*(rate+move.abs()+plastic).sigmoid()
            z=z+forget*((write+move).tanh()-z)
            corr=t.cat([ang/.08,vel/3.,.90*source.tanh()*confidence,
                        q/.08,shear/1.5,.90*current.tanh()*confidence],1)
            result.append(packet[:,1:]+corr)
        return t.stack(result,1).reshape(n,a,steps,6)
    def forward(self,x,c,f):return self.evolve(self.start(x,c),f)

class Comparison(nn.Module):
    def __init__(self,w,mode):
        super().__init__();self.mode=mode
        if mode=='legacy':self.impl=old.Joint('joint',w)
        else:
            self.impl=old.Control(mode,w)
            # Both command history and the exact same replay and held suffix residuals.
            self.past=nn.Linear(14,w)
    def forward(self,x,c,f):
        if self.mode=='legacy':return self.impl(x[:,:,:7],c,f)
        body=self.impl;n,a,l,_=f.shape
        hist=self.past(x);context=body.ctx(c)
        forced=body.enc(f.flatten(0,1))
        if self.mode=='gru':
            seed=body.body(hist)[1][-1]+context
            out=body.future(forced,duplicate(seed,a)[None].contiguous())[0]
        elif self.mode=='attention':
            seed=body.body(hist+body.pos[:48]).mean(1)+context
            out=body.future(forced+duplicate(seed,a)[:,None]+body.pos[48:48+l],src_mask=body.mask[:l,:l])
        else:
            seed=body.body(hist).mean(1)+context
            out=body.future(forced+duplicate(seed,a)[:,None])
        return f[...,1:]+body.out(out).float().reshape(n,a,l,6)
def build(mode,w):
    assert mode in MODES
    if mode in ('legacy','gru','attention','point'):return Comparison(w,mode)
    return Ports(w,mode)
@lru_cache(None)
def width(mode,level):
    with t.device('meta'):
        lo,hi=1,250
        def err(i):return old.parameter_count(build(mode,i*8))-LEVEL[level]
        while lo+1<hi:
            mid=(hi+lo)//2
            if err(mid)<0:lo=mid
            else:hi=mid
        return 8*min((lo,hi),key=lambda i:abs(err(i)))
def model(mode,level):return build(mode,width(mode,level))
