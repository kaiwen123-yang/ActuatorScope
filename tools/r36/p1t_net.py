"""One recurrent electromechanical observer. The same transition generates prefix and future.
No teacher parameters, group, intervention indices, target trajectories, or sibling in this module.
"""
from functools import lru_cache
import torch as t
from torch import nn
import torch.nn.functional as F
from p1s_net import Consequence,zero,tile,count,D as LATENT
from p1t_evidence import FEATURES,PRIOR,OFFSETS,BLOCK
MODES=('joint','gru','equal','nochart','noc','nopeak','nolabel','single','norest','unpaired')
PARAMS=2850000
def mlp(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
def combine(x,weight):
    # Time-varying physical channels may be combined only with the currently trusted weights.
    y=x[...,1:].unflatten(-1,(8,6))
    ref=(y*weight[...,None]).sum(-2)
    spread=((y-ref[...,None,:]).square()*weight[...,None]).sum(-2).clamp(min=1.e-10).sqrt()
    return t.cat((x[...,:1],y[...,0,:],ref,spread,weight[...,:1],weight[...,-2:].sum(-1,keepdim=True)),-1)
def same_until(plan):
    return (plan[...,0]-plan[...,:1,:,0]).abs().gt(1.e-7).to(t.float32).cumsum(-1).gt(0.)
class Decision(nn.Module):
    """C compares benefits and adverse increments. Every peak warning is indexed by time and channel."""
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.core=Consequence()
        self.contact=mlp(2*(LATENT+6)+5,96,2)
        self.pool=mlp(6,32,2)
        zero(self.pool[-1])
    def forward(self,plan,y,latent):
        if self.mode=='noc':plan,y,latent=plan.detach(),y.detach(),latent.detach()
        r=self.core(plan,y,latent)
        if self.mode=='nopeak':return t.cat((r,r.new_zeros(*r.shape[:-1],20)),-1)
        event=t.cat((latent,y),-1)
        fixed=event[...,:1,:,:].expand_as(event)
        limit=y[...,:1,:,4:6].abs().amax(-2,keepdim=True)
        pressure=y[...,4:6].abs()-limit
        u=plan[...,0:1]
        started=same_until(plan)[...,None]
        x=t.cat((event,event-fixed,pressure,pressure*pressure,u-u[...,:1,:,:]),-1)
        # The shared command prefix is unable to exceed the reference peak.
        logits=self.contact(x).float()-3.+6.*pressure
        logits=t.where(started,logits,-20.)
        prob=logits.sigmoid()
        profile=t.cat((prob.amax(-2),prob.mean(-2),pressure.amax(-2)),-1)
        events=r[...,10:12]+self.pool(profile).float()
        return t.cat((r[...,:10],events,logits.flatten(-2)),-1)

class Joint(nn.Module):
    """A gates mechanism-specific memory. B predicts a shared shaft impulse and advances both sides.
    Stored residual coordinates are transported when an accepted physical interpretation moves.
    """
    def __init__(self,width,mode):
        super().__init__()
        assert width%5==0
        self.mode=mode;self.w=w=width
        self.register_buffer('prior',t.tensor(PRIOR).log())
        self.seed=mlp(18,w,2*w)
        self.mech=mlp(2*w+8*(FEATURES+8)+18+8,w*2,2*w+5+4+8)
        self.forcing=mlp(49+21,w,2*w)
        self.material=nn.Linear(w,2*w,bias=False)
        self.recur=nn.Linear(w+4,2*w,bias=False)
        self.force=mlp(2*w+25,w,12+LATENT)
        self.absorb=mlp(w+4+3+3+6,w,2*w+2)
        self.transport=mlp(2*w+15,w,2)
        self.action=Decision(mode)
        with t.no_grad():
            self.force[-1].weight[:12].zero_();self.force[-1].bias[:12].zero_()
            self.mech[-1].bias[-12:-8].fill_(-.45)
    def initial(self,c):
        m,h=self.seed(c).float().tanh().chunk(2,1)
        return m,h,c.new_zeros((len(c),4)),c.new_full((len(c),4),-3.),self.prior[None].expand(len(c),-1),c,c.new_zeros((len(c),1))
    def weights(self,state):
        w=state[4].softmax(-1)
        if self.mode=='single':w=t.cat((t.ones_like(w[:,:1]),t.zeros_like(w[:,1:])),1)
        return w
    def block_features(self,state,x):
        if self.mode=='single':x=t.cat([x[...,:1],x[...,1:7].repeat(1,1,8)],-1)
        mix=self.weights(state)
        a=combine(x,mix[:,None].expand(-1,x.size(1),-1))
        feed=self.forcing(t.cat((a,x),-1))+self.material(state[0])[:,None]
        return a,feed
    def advance(self,state,r,drive):
        m,h,e,logits,weight,c,change=state
        ref=r[:,7:13]
        quiet=(1.+(r[:,:1]/.055).square()+(ref[:,1:2]/.055).square()+(ref[:,2:3]/.10).square()).reciprocal()
        if self.mode=='norest':quiet=quiet*0.
        pressure,rate=(drive+self.recur(t.cat((h,e),1))).float().chunk(2,1)
        h=(h+(.025+.92*rate.sigmoid())*(pressure.tanh()-h))*(1.-.26*quiet)
        y=self.force(t.cat((m,h,e,r),1)).float()
        motor,load,offset,stiff,drag,preload,scale,packet,end,current,dv,dw=y[:,:12].split(1,1)
        # Error coordinates relative to the posterior physical motion.
        a,v,q,w=e.split(1,1)
        a=a*.08;v=v*3.;q=q*.08;w=w*3.
        J=(.003+.00925*(c[:,:1]+1.)+.0085*change).clamp(.003,.0215)*(1.+.48*scale.tanh())
        dt=.02
        dm=.00145/(dt*dt)+.155/dt+18.;dl=J/(dt*dt)+.055/dt
        va=(.00145/dt*v-18.*a+1.75*motor.tanh())/dm
        vq=(J/dt*w+.93*load.tanh())/dl
        k=4.+178.*stiff.sigmoid()
        b=k+(.025+.54*drag.sigmoid())/dt
        tau=(k*(a-q-.011*offset.tanh())+b*(va-vq)+.45*preload.tanh())/(1.+b*(1./dm+1./dl))
        da=va-tau/dm;dq=vq+tau/dl
        survival=1.-.24*quiet
        next_e=t.cat(((a+da)/.08,da/(3.*dt)+.27*dv.tanh(),(q+dq)/.08,dq/(3.*dt)+.24*dw.tanh()),1)*survival
        corrections=t.cat((next_e[:,:2],packet.tanh(),next_e[:,2:3],tau/1.5+.52*end.tanh(),current.tanh()),1)
        return (m,h,next_e,logits,weight,c,change),ref+corrections,y[:,12:]
    def observe(self,state,measured,y):
        m,h,e,logits,w,c,change=state
        assert measured.shape[-1]==3
        residual=measured-y[:,:3]
        x=t.cat((h,e,measured,(15.*residual).asinh(),y),1)
        proposal,rate,gain=t.split(self.absorb(x).float(),[self.w,self.w,2],1)
        h=h+rate.sigmoid()*(proposal.tanh()-h)
        e=t.cat((e[:,:2]+gain.sigmoid()*residual[:,:2],e[:,2:]),1)
        return m,h,e,logits,w,c,change
    def update(self,state,info,taps):
        m,h,e,logits,old,c,change=state
        if self.mode=='single':info=info*0.;taps=taps*0.
        reads=t.cat((m,h,info.flatten(1),taps.flatten(1),c,e,logits.sigmoid()),1)
        z=self.mech(reads).float()
        ask,rate,authority,flags,votes=t.split(z,[self.w,self.w,5,4,8],1)
        permission=info[:,1:6,0]
        if self.mode in ('equal','single'):permission=t.ones_like(permission)
        alpha=permission*(.18+.82*authority.sigmoid())
        inc=rate.sigmoid()*(ask.tanh()-m)
        next_m=m+(inc.unflatten(-1,(5,self.w//5))*alpha[...,None]).flatten(1)
        next_flags=logits+alpha[:,:4]*(9.*flags.tanh()-logits)
        common=alpha.amax(1,keepdim=True)
        allot=t.cat((common,alpha,common,common),1)
        goal=self.prior[None]+3.*info[:,:,15]+5.*votes.tanh()
        new=old+allot*(goal-old)
        inferred=(new.softmax(-1)*info[:,:,4]).sum(1,keepdim=True)
        change=change+alpha[:,:1]*(inferred-change)
        interim=(next_m,h,e,next_flags,new,c,change)
        if self.mode!='nochart':
            before=(self.weights(state)[:,:,None]*taps[:,:,:4]).sum(1)
            after=(self.weights(interim)[:,:,None]*taps[:,:,4:]).sum(1)
            # Keep the corrected observed coordinates exactly continuous, except for the
            # observation already applied. On the unseen load side allow a learned update
            # toward the new physical solution. Never apply the same displacement twice.
            shift=after-before
            projected=e-shift
            token=t.cat((next_m,h,shift,projected,next_flags.sigmoid(),before[:,:3]),1)
            blend=self.transport(token).float().sigmoid()*common
            e=t.cat((projected[:,:2],(1.-blend)*projected[:,2:]),1)
        return (next_m,h,e,next_flags,new,c,change),alpha
    def autonomous(self,state,x):
        # This path has no receive/update operations. Every action owns a copy.
        channels,drive=self.block_features(state,x)
        ys=[];latent=[]
        for k in range(x.size(1)):
            state,y,z=self.advance(state,channels[:,k],drive[:,k])
            ys.append(y);latent.append(z)
        return state,t.stack(ys,1),t.stack(latent,1),channels
    def scan(self,state,x,rx,supports,taps,cuts=()):
        assert x.size(1)==rx.size(1)==supports.size(1)*BLOCK==taps.size(1)*BLOCK
        outputs=[];belief=[];selected=[];weights=[];stores=[]
        for j in range(supports.size(1)):
            channels,drive=self.block_features(state,x[:,j*BLOCK:(j+1)*BLOCK])
            for k in range(BLOCK):
                state,y,_=self.advance(state,channels[:,k],drive[:,k])
                outputs.append(y)
                state=self.observe(state,rx[:,j*BLOCK+k],y)
            state,alpha=self.update(state,supports[:,j],taps[:,j])
            belief.append(state[3]);selected.append(alpha);weights.append(self.weights(state))
            if j+1 in cuts:stores.append(state)
        return state,t.stack(outputs,1),t.stack(belief,1),t.stack(selected,1),t.stack(weights,1),stores
    def forecast(self,state,plans):
        n,b,h,w=plans.shape
        copied=tuple(tile(r,b)for r in state)
        _,y,latent,cmd=self.autonomous(copied,plans.flatten(0,1))
        y=y.reshape(n,b,h,6)
        risk=self.action(cmd.reshape(n,b,h,21),y,latent.reshape(n,b,h,LATENT))
        return y,risk
    def forward(self,context,x,rx,support,taps,plans):
        _,obs,flags,rates,prob,states=self.scan(self.initial(context),x,rx,support,taps,OFFSETS)
        current=tuple(t.stack(a,1).flatten(0,1)for a in zip(*states))
        y,r=self.forecast(current,plans.flatten(0,1))
        shape=(len(context),len(OFFSETS))
        return obs,y.unflatten(0,shape),r.unflatten(0,shape),flags,rates,prob
class Control(Joint):
    """Same sensor tape, all eight trajectories and posterior diagnostics, same auxiliary and C losses.
    A regular two-layer GRU reads a shifted event stream. Forecast observations are always missing.
    """
    def __init__(self,width,mode):
        nn.Module.__init__(self)
        self.mode=mode;self.w=w=width
        self.register_buffer('prior',t.tensor(PRIOR))
        self.seed=nn.Linear(18,w*2)
        self.project=nn.Linear(49+21+4+8*(FEATURES+8),w)
        self.layer1=nn.GRU(w,w,batch_first=True)
        self.layer2=nn.GRU(w,w,batch_first=True)
        self.decoder=mlp(w,w,6+LATENT)
        self.flag=mlp(w+8*(FEATURES+8)+3,w//2,4)
        self.action=Decision(mode)
        with t.no_grad():
            self.decoder[-1].weight[:6].zero_();self.decoder[-1].bias[:6].zero_()
            self.flag[-1].bias.fill_(-3.)
    def initial(self,c):
        h,z=self.seed(c).float().tanh().chunk(2,1)
        return h,z,c.new_zeros((len(c),4+8*(FEATURES+8))),self.prior[None].expand(len(c),-1)
    def step(self,state,x,event,mass):
        h,z,last,_=state
        cmd=combine(x,mass)
        obs=t.cat((last[:,None],event[:,:-1]),1)
        read=self.project(t.cat((x,cmd,obs),2))
        a=self.layer1(read,h[None].contiguous())[0]
        b=self.layer2(a,z[None].contiguous())[0]
        y=self.decoder(b).float()
        return a,b,cmd[:,:,7:13]+y[:,:,:6],y[:,:,6:],cmd
    def autonomous(self,state,x):
        h,z,last,mass=state
        a,b,y,latent,cmd=self.step(state,x,last.new_zeros((len(x),x.size(1),last.size(1))),mass[:,None].expand(-1,x.size(1),-1))
        return (a[:,-1],b[:,-1],last*0.,mass),y,latent,cmd
    def scan(self,state,x,rx,supports,taps,cuts=()):
        n,j=supports.shape[:2]
        assert x.size(1)==rx.size(1)==j*BLOCK
        phase=t.cat((supports.flatten(-2),taps.flatten(-2)),2)
        impulse=F.pad(phase[:,:,None],(0,0,BLOCK-1,0)).flatten(1,2)
        event=t.cat((rx,t.ones_like(rx[:,:,:1]),impulse),2)
        known=supports[:,:,:,16]
        weights=t.cat((state[3][:,None],known[:,:-1]),1).repeat_interleave(BLOCK,1)
        a,b,y,_,_=self.step(state,x,event,weights)
        logits=self.flag(t.cat((b[:,BLOCK-1::BLOCK],phase,rx[:,BLOCK-1::BLOCK]),2)).float()
        def here(q):return a[:,q*BLOCK-1],b[:,q*BLOCK-1],event[:,q*BLOCK-1],known[:,q-1]
        return here(j),y,logits,logits.new_zeros((n,j,5)),known,[here(q)for q in cuts]
def build(mode,w):
    assert mode in MODES
    return Control(w,mode)if mode=='gru'else Joint(w,mode)
@lru_cache(None)
def width(mode):
    step=8 if mode=='gru'else 10
    def size(n):return count(build(mode,n*step))
    with t.device('meta'):
        a=4;b=120
        while b-a>1:
            m=(a+b)//2
            if size(m)>PARAMS:b=m
            else:a=m
        return step*min((a,b),key=lambda i:abs(PARAMS-size(i)))
def model(mode):return build(mode,width(mode))
