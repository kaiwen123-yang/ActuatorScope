"""P1P secondary experiment: coupled signed observer, work from sub-interval force moments."""
import torch as t
from torch import nn
from functools import lru_cache
from p1p_net import duplicate,zeros,lag
from p1l import parameter_count

class Impulse(nn.Module):
    def __init__(self,w,mode):
        super().__init__()
        self.mode=mode
        self.seed=nn.Linear(12,2*w)
        # Two observations per update. The two slots preserve their temporal order.
        self.write=nn.Sequential(nn.Linear(48,w),nn.SiLU(),nn.Linear(w,6*w))
        self.memory=nn.Linear(2*w,6*w,bias=False)
        self.context=nn.Sequential(nn.Linear(2*w+26,2*w),nn.SiLU(),nn.Linear(2*w,w+3))
        self.command=nn.Sequential(nn.Linear(23,w),nn.SiLU(),nn.Linear(w,6*w))
        self.work=nn.Linear(5,6*w,bias=False)
        self.port=nn.Sequential(nn.Linear(3*w+12,w),nn.SiLU(),nn.Linear(w,13))
        zeros(self.port[-1])
    def update(self,event,m,z,stop):
        # Separate a slowly retained load trace and a releasing strain. Exchange is equal and opposite.
        load,slip,mobility,release,couple,advance=(event+self.memory(t.cat([m,z],1))).float().chunk(6,1)
        k=.02+.90*mobility.sigmoid()
        decay=.04+.85*release.sigmoid()
        a=m+k*(load.tanh()-m)
        b=z+decay*(slip.tanh()-z)
        b=b*(1-.44*stop)
        flux=.43*couple.sigmoid()*(a-b+.30*advance.tanh())
        return a-flux,b+flux
    def history(self,x,c):
        obs=t.cat([x[...,:4],x[...,7:13]],-1)
        delta=obs-lag(obs,1)
        drive=t.cat([x,delta],-1).reshape(len(x),24,48)
        events=self.write(drive)
        rest=(1.+(x[:,:,0:1]/.028).square()+(x[:,:,2:3]/.05).square()).reciprocal()
        rest=rest.reshape(len(x),24,2).mean(2,keepdim=True)
        m,z=self.seed(c).float().tanh().chunk(2,-1)
        for e,r in zip(events.unbind(1),rest.unbind(1)):
            m,z=self.update(e,m,z,r)
        h=self.context(t.cat([m,z,x[:,-1],c],1)).float()
        code=h[:,:-3];inertia,damping,gate=h[:,-3:].chunk(3,1)
        j=.0025+.022*inertia.sigmoid()
        cost=c[:,9:10].expm1()
        return m,z,code,j,damping,gate,cost/(cost+.16),x[:,-1,:1]
    def forward(self,x,c,plan):
        n,a,steps,_=plan.shape
        m,z,code,j,d,gain,level,cmd=[duplicate(v,a)for v in self.history(x,c)]
        seq=plan.flatten(0,1)
        changes=seq[:,:,:1]-t.cat([cmd[:,None],seq[:,:-1,:1]],1)
        events=self.command(t.cat([seq,lag(seq,1),lag(seq,2),changes,changes.cumsum(1)],2))
        angle=t.zeros_like(j);v=angle;q=angle;w=angle;transfer=angle
        h=.02;jm=.00145
        am=jm/h**2+19+.13/h;al=j/h**2+(.03+.14*d.sigmoid())/h
        outputs=[]
        for e,inp in zip(events.unbind(1),seq.unbind(1)):
            previous=t.cat([angle/.025,v/1.2,q/.025,w/1.2,transfer/.35],1)
            still=(1.+(inp[:,:1]/.028).square()+(inp[:,2:3]/.05).square()).reciprocal()
            m,z=self.update(e+self.work(previous),m,z,still)
            ans=self.port(t.cat([m,z,code,previous,inp],1)).float()
            u,l,gap,bias,s,r,src,current,support,v_m,v_l,v_s,scale=ans.split(1,1)
            budget=(gain+support-.3).sigmoid()*level
            # Backward displacement solve represents the force moment weighted toward early times.
            da0=(jm/h*v-19*angle+budget*.95*u.tanh())/am
            dq0=(j/h*w+budget*.44*l.tanh())/al
            k=6.+180*s.sigmoid();imp=k+(.02+.64*r.sigmoid())/h
            transfer=(k*(angle-q-.011*budget*gap.tanh())+imp*(da0-dq0)+
                      .45*budget*bias.tanh())/(1.+imp*(1./am+1./al))
            da=da0-transfer/am;dq=dq0+transfer/al
            angle=angle+da;q=q+dq
            # Average angular speed is displacement/h. Endpoint minus average equals
            # h/J times the normalized late-weighted torque integral. Same transferred moment at both ports.
            late=budget*scale.sigmoid() if self.mode=='moment'else budget*0.
            moment=.21*late*v_s.tanh()
            v=da/h+h*(.32*late*v_m.tanh()-moment)/jm
            w=dq/h+h*(.26*late*v_l.tanh()+moment)/j
            # Do not call the interval moment an instantaneous torque measurement.
            y=t.cat([angle/.08,v/3.,.9*src.tanh()*budget,q/.08,transfer/1.5,.9*current.tanh()*budget],1)
            outputs.append(inp[:,1:]+y)
        return t.stack(outputs,1).reshape(n,a,steps,6)
@lru_cache(None)
def width():
    with t.device('meta'):
        return min(range(192,385,8),key=lambda w:abs(parameter_count(Impulse(w,'moment'))-2950000))
def model(mode):
    assert mode in ('moment','locked')
    return Impulse(width(),mode)
