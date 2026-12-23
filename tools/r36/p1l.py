"""P1L. Causal 20 ms increment model in joint motor/load coordinates.
Inputs are a past tape, fit context and (command, optional nominal forecast) per prospective step.
"""
import torch as t
from torch import nn
import math
from functools import lru_cache
MODES=('joint','nomemory','untied','cold','gru','attention','point','ssm','residual','rawgru','rawattn')
TARGET=(34000,100000,300000,1000000,3000000,10000000)
def dense(d,w,out):
    return nn.Sequential(nn.Linear(d,w),nn.SiLU(),nn.Linear(w,out))
def repeat(x,a):
    return x[:,None,:].expand(-1,a,-1).reshape(-1,x.size(-1))
def parameter_count(model):
    return sum(q.numel()for q in model.parameters() if q.requires_grad)
def last_zero(layer):
    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

class Tape(nn.Module):
    """Two statistics per carrier, with observation-conditioned write and release."""
    def __init__(self,w):
        super().__init__()
        self.enc=dense(14,w,3*w)
        self.register_buffer('rate',t.linspace(-4,1,w))
    def events(self,x,prior):
        prev=t.cat([prior[:,None],x[:,:-1]],1)
        u=x[...,0:4];v=prev[...,0:4]
        d=u-v
        signed=t.cat([u[...,0:1]-u[...,1:2],u[...,2:3]*u[...,3:4],d[...,0:1]*v[...,3:4]],-1)
        key=self.enc(t.cat([x,d,signed],-1)).float()
        value,gate,decay=key.chunk(3,-1)
        rate=.002+.55*(self.rate+decay).sigmoid()
        weight=gate.sigmoid()
        return rate,value.tanh()*weight,weight
    def history(self,x):
        rate,mass,weight=self.events(x,t.zeros_like(x[:,0]))
        factor=(rate.cumsum(1)-rate.sum(1,keepdim=True)).exp()
        return ((factor*mass).sum(1),(factor*weight).sum(1),x[:,-1])
    def update(self,previous,x):
        n,d,prior=previous
        rate,mass,weight=self.events(x[:,None],prior)
        a=(-rate[:,0]).exp()
        return a*n+mass[:,0],a*d+weight[:,0],x

class Joint(nn.Module):
    # Implicit ports operate on deviations around a nominal trajectory.
    # In cold mode that trajectory is identically zero.
    def __init__(self,mode,w):
        super().__init__()
        self.mode=mode
        self.tape=Tape(w)
        self.history_map=nn.Sequential(nn.Linear(2*w+19,2*w),nn.SiLU(),nn.Linear(2*w,w+17))
        self.cell=nn.Sequential(nn.Linear(w+7+4+16+1,2*w),nn.SiLU(),nn.Linear(2*w,w),nn.SiLU(),
                                nn.Linear(w,9+32))
        self.cold=mode=='cold'
        if not self.cold:last_zero(self.cell[-1])
    def start(self,memory,ctx):
        n,d,last=memory

        if self.cold:ctx=t.zeros_like(ctx)
        learned=self.history_map(t.cat([n/(d+.05),d.log1p()*.25,last,ctx],1)).float()
        h,z,j=learned[:,:-17],learned[:,-17:-1],learned[:,-1:]
        inertia=.003+.019*j.sigmoid()
        x=last.new_zeros(len(last),4)
        if self.cold:
            x=t.cat([.08*last[:,1:2],3*last[:,2:3],.08*last[:,1:2],3*last[:,2:3]],1)
        return h,z.tanh(),inertia,x,last[:,:1]
    def rollout(self,state,plan):
        n,a,steps,_=plan.shape
        h,z,j,x,prev=[repeat(v,a) for v in state]
        if self.cold:
            plan=t.cat([plan[...,:1],t.zeros_like(plan[...,1:])],-1)
        dt=.02
        # Effective impedances for backward Euler. Jm is the known reflected inertia.
        am=.00145/dt**2+.13/dt+19.
        al=j/dt**2+.055/dt
        ang,vel,q,w=x.split(1,1)
        records=[]
        for packet in plan.reshape(n*a,steps,7).unbind(1):
            u,ref=packet[:,:1],packet[:,1:]
            state=t.cat([ang/.08,vel/3,q/.08,w/3],1)
            if self.mode=='nomemory':z=t.zeros_like(z)
            y=self.cell(t.cat([h,packet,state,z,u-prev],1)).float()
            key,write,leak=t.split(y,[9,16,16],1)
            drive,grip,release,slip,stiff,damp,current,source,free=key.split(1,1)
            # Unloaded step displacements; positive bounded stiffness/damping couple only relative motion.
            kd=12.+160.*stiff.sigmoid()
            cd=.035+.48*damp.sigmoid()
            motor=(.00145/dt*vel-19.*ang+(.46 if not self.cold else 3.6)*drive.tanh())/am
            load=(j/dt*w+(.19 if not self.cold else .6)*slip.tanh()-.06*free.sigmoid()*w)/al
            gap=.006*release.tanh()
            # State-dependent transfer bias and prestrain. One shared scalar impulse, opposite signs.
            imp=kd+cd/dt
            force=kd*(ang-q-gap)+imp*(motor-load)+.22*grip.tanh()
            force=force/(1.+imp*(1./am+1./al))
            # Untied replaces the load-side transfer with an independent signed port.
            coupled=force if self.mode!='untied' else .8*free.tanh()
            da=motor-force/am
            dq=load+coupled/al
            ang=ang+da;q=q+dq;vel=da/dt;w=dq/dt
            # Relative displacement changes memory before the next action.
            rate=.01+.65*(leak+(da-dq).abs()/.006).sigmoid()
            z=z+rate*((write+(da-dq)/.015).tanh()-z)
            cscale=1.8 if self.cold else .45
            correction=t.cat([ang/.08,vel/3,cscale*source.tanh(),q/.08,force/1.5,cscale*current.tanh()],1)
            records.append(ref+correction)
            prev=u
        return t.stack(records,1).reshape(n,a,steps,6)
    def forward(self,x,c,plan):
        memory=self.tape.history(x)
        if self.mode=='nomemory':
            _,v,d=self.tape.events(x,t.zeros_like(x[:,0]))
            memory=(v.sum(1),d.sum(1),x[:,-1])
        return self.rollout(self.start(memory,c),plan)

class Control(nn.Module):
    """Independent general-purpose learners. Commands/nominal values can only affect their suffix."""
    def __init__(self,mode,w):
        super().__init__()
        self.mode=mode
        self.raw=mode.startswith('raw')
        self.enc=None if mode=='residual' else nn.Linear(7,w)
        self.ctx=nn.Linear(12,w)
        if mode in ('gru','rawgru'):
            self.body=nn.GRU(w,w,2,batch_first=True)
            self.future=nn.GRU(w,w,1,batch_first=True)
        elif mode in ('attention','rawattn'):
            self.body=nn.TransformerEncoderLayer(w,4,2*w,dropout=0.,batch_first=True,norm_first=True)
            self.future=nn.TransformerEncoderLayer(w,4,2*w,dropout=0.,batch_first=True,norm_first=True)
            self.pos=nn.Parameter(t.randn(58,w)*.02)
            self.register_buffer('mask',t.ones(10,10,dtype=t.bool).triu(1))
        elif mode=='ssm':
            self.body=dense(w,2*w,2*w)
            self.future=dense(2*w,2*w,w)
        elif mode=='point':
            self.body=dense(w,2*w,w)
            self.future=dense(w,2*w,w)
        elif mode=='residual':
            self.body=dense(48*7,w,w)
            self.future=dense(w+10*7,w,w)
            self.register_buffer('tri',t.ones(10,10).tril())
        else:raise KeyError(mode)
        self.out=dense(w,w,6)
        if not self.raw:last_zero(self.out[-1])
    def forward(self,x,c,plan):
        n,a,l,_=plan.shape
        if self.raw:
            plan=t.cat([plan[...,:1],t.zeros_like(plan[...,1:])],-1)
            c=t.zeros_like(c)
        b=self.ctx(c)
        f=plan.reshape(n*a,l,7)
        if self.mode=='residual':
            h=repeat(self.body(x.flatten(1))+b,a)
            prefix=(f[:,None]*self.tri[None,:,:,None]).flatten(2)
            z=self.future(t.cat([h[:,None].expand(-1,l,-1),prefix],2))
        else:
            h=self.enc(x)
            v=self.enc(f)
            if self.mode in ('gru','rawgru'):
                q=self.body(h)[1][-1]+b
                z=self.future(v,repeat(q,a).unsqueeze(0).contiguous())[0]
            elif self.mode in ('attention','rawattn'):
                q=self.body(h+self.pos[:48]).mean(1)+b
                z=self.future(v+repeat(q,a)[:,None]+self.pos[48:48+l],src_mask=self.mask[:l,:l])
            elif self.mode=='point':
                q=self.body(h).mean(1)+b
                z=self.future(v+repeat(q,a)[:,None])
            else:
                d,k=self.body(h).float().chunk(2,-1)
                alpha=.2*d.sigmoid()
                q=(k*(alpha.cumsum(1)-alpha.sum(1,keepdim=True)).exp()*alpha).sum(1)+b
                q=repeat(q,a)
                steps=[]
                for u in v.unbind(1):
                    q=.55*q+.45*self.future(t.cat([q,u],1)).tanh()
                    steps.append(q)
                z=t.stack(steps,1)
        return self.out(z).float().reshape(n,a,l,6)+plan[...,1:]

def build(mode,w):
    return Joint(mode,w) if mode in MODES[:4]else Control(mode,w)
@lru_cache(None)
def width(mode,level):
    low,high=1,512
    def deviation(k):return parameter_count(build(mode,k*8))-TARGET[level]
    with t.device('meta'):
        while low+1<high:
            mid=(low+high)//2
            if deviation(mid)<0:low=mid
            else:high=mid
        return 8*min([low,high],key=lambda k:abs(deviation(k)))
def model(mode,level):
    return build(mode,width(mode,level))
