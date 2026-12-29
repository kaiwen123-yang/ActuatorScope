"""Observable and mechanistic alternatives for the same 50-ms intervention protocol.

Only packet() sees the observed prefix. No plant, future input generator, driver code,
next received packet, noiseless state or true next reference is available to forward().
"""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss
from dx_task import P,N,L,T,D,plant

KINDS=("raw","gru","residual","structured","joint","gru_joint")
WIDTH=128
SCALE=np.r_[np.repeat([.003,.095,.090,.060],6),[.19,.19,.36],
            np.repeat([.14,.085,.098,.056],6),[.0025]*3]
SC_ACT=np.r_[np.repeat([.00065,.027,.027,.019],6),[.045,.045,.075],
            np.repeat([.055,.030,.034,.021],6),[.0006]*3]
# More sensitivity to small distal-axis loads. Clipped joint limits are not normalized away.
DISTAL=np.tile([1.,1.,1.,.7,.8,.45],4)
SCALE[:24]*=DISTAL;SC_ACT[:24]*=DISTAL
SCALE[27:51]*=DISTAL;SC_ACT[27:51]*=DISTAL
INPUTS=("q","obs","u","base","goal","m0","filt","res","mat","g0","J","tip","changes","gain")
STATE=np.r_[np.repeat([.045,.25,.045,.25,.55],6),4.]
HIST=np.r_[np.repeat([.045,.55,.045,.011,.35],6),STATE,np.repeat([.003,.20],6)]
def cat(*args):return torch.cat(args,-1)
def repeat(x,n):return x[:,None].expand(-1,n,*x.shape[1:]).flatten(0,1)
def affine(n,h,k):return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,k))
def buffers(self,**kw):
    for k,a in kw.items():self.register_buffer(k,torch.tensor(a,dtype=torch.float32))

def packet(x):
    q=x["q"]
    a=x["obs"][:,:,:6]-q[:,None]
    b=x["obs"][:,:,6:]-x["obs"][:,:1,6:]
    old=cat(a[:,:1],b[:,:1])
    delta=torch.diff(cat(a,b),dim=1,prepend=old)
    u=x["u"]-q[:,None]
    prev=torch.cat([torch.zeros_like(u[:,:1]),u[:,:-1]],dim=1)
    h=cat(a,b,prev,delta,x["filt"],x["res"])
    ctx=cat(q,x["g0"]*.3,x["J"].flatten(1)*2.,x["m0"][:,None]*3.)
    return h,ctx

class Decoder(nn.Module):
    def __init__(self,kind,width=WIDTH):
        super().__init__()
        assert kind in KINDS
        self.kind=kind
        self.direct=kind in ("raw","gru","gru_joint")
        self.drive=kind in ("structured","joint")
        self.action=kind in ("joint","gru_joint")
        h=width
        self.proj=nn.Linear(len(HIST),h)
        self.ctx=affine(31,h,h)
        self.past=nn.GRU(h,h,batch_first=True)
        self.last=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU())
        self.eta=nn.Linear(h,25)
        self.pre=nn.Sequential(nn.Linear(31+30,h),nn.SiLU())
        self.step=nn.GRUCell(h,h)
        self.post=affine(h,h,54)
        self.score=nn.Linear(h,1)
        buffers(self,k=plant.K,kt=plant.KT,d=plant.D,kp=plant.KP,kd=plant.KD,sx=STATE,
                sh=HIST,scale=SCALE,sa=SC_ACT,grav=np.array([0.,0.,9.81]),
                brush=np.array([.052,.085,.074,.020,.020,.009])/plant.KP,
                weight=np.r_[np.ones(24),np.full(3,2.),np.full(24,.55),np.ones(3)])
    def encode(self,x):
        hist,cfg=packet(x)
        p=hist[:,-1]
        z=p[:,30:61]
        q,i=p[:,:6],p[:,6:12]
        w=(q-hist[:,-2,:6])/.05
        if self.kind=="raw":
            hist=cat(hist[:,:,:30],torch.zeros_like(hist[:,:,30:]))
            z=cat(q,w,q,w,i,torch.zeros_like(p[:,:1]))
        ctx=self.ctx(cfg)
        h=self.last(self.past(self.proj((hist/self.sh).clamp(-12.,12.)),ctx[None])[0][:,-1]+ctx)
        z=cat(z[:,:12],q,z[:,18:24],i,z[:,30:])
        return h,z
    def forward(self,x):
        h,st=self.encode(x)
        b,n=x["gain"].shape
        e=self.eta(h)
        # F is the hidden payload scale reconstructed from history, not the sensor label.
        mass=(x["m0"][:,None]+.12*e[:,:1]).clamp(.08,.85)
        q0=x["q"]
        initial=x["u"][:,-1]-q0
        issued=x["u"][:,-2]-q0
        goal=x["goal"]-q0[:,None]
        base=x["base"]-q0[:,None]
        change=nn.functional.pad(x["changes"],(0,0,0,L-D))
        gain=x["gain"].reshape(b*n,1)
        def expand(t):return repeat(t,n)
        refs=expand(base)+change.flatten(0,1)
        target=expand(goal)
        m=expand(mass)
        state=expand(st[:,:30])
        f=-9.81*m
        old=expand(issued)
        u0=expand(initial)
        J=expand(x["J"]);mat=expand(x["mat"]);g=expand(x["g0"])
        zero=expand(q0);p0=expand(x["tip"])
        h=expand(h)
        e=expand(e[:,1:]).tanh()
        dk,dd,hz,drag=e.split(6,-1)
        extra=torch.zeros_like(old)
        bristle=torch.zeros_like(old)
        tau0=(state[:,:6]-state[:,12:18])*self.k+(state[:,6:12]-state[:,18:24])*self.d
        yy=[];uu=[]
        for j in range(T):
            a,v,q,w,i=state.split(6,-1)
            if j==0:u=u0
            else:
                demand=refs[:,j-1]+gain*(target[:,j-1]-q)
                u=(old+(demand-old).clamp(-.025,.025)).clamp(-.12,.12)
            inc=u-old
            query=cat(cat(state,f)/self.sx,(u-q)/.028,inc/.014,old/.075,(a-q)*self.k/.35,
                      (i*self.kt-tau0)/.15).clamp(-12.,12.)
            h=self.step(self.pre(query),h)
            z=self.post(h)
            if self.direct:
                # Strong ordinary GRUs also receive the slope of the command and a current anchor.
                qn=q+.53*inc+.009*z[:,:6]
                vn=(qn-q)/.05+.15*z[:,12:18]
                inn=.60*i+.18*z[:,6:12]
                tau=inn*self.kt+.09*z[:,18:24]
                state=cat(qn+tau/self.k,vn,qn,vn,inn)
            else:
                if self.drive:
                    # A bounded global correction to proportional gain, damping and command lag,
                    # plus a recurrent local deviation. Friction memory is continuous at a fork.
                    bristle=(bristle+.05*v/.003)/(1.+.05*abs(v)/.003)
                    offset=(.22*dk*(u-a)-.15*dd*self.kd/self.kp*v
                            -.16*(1.+hz)*inc-(1.+drag)*self.brush*bristle+.0035*z[:,:6])
                else:offset=torch.zeros_like(u)
                v0=cat(state,u+offset,old+extra,f)
                base_step=torch.bmm(mat,v0.unsqueeze(-1)).squeeze(-1)
                aa,av,qn,vn,inn=base_step.split(6,-1)
                # Common translation of joint and rotor preserves their extension.
                shift=.0018*z[:,:6] if not self.drive else .0006*z[:,18:24]
                corr=.04*z[:,12:18]
                inn=inn+.09*z[:,6:12]
                # Do not force the absolute shaft torque to equal motor current.
                stretch=(aa-qn)*self.k+(av-vn)*self.d
                tau=stretch+.05*z[:,18:24]
                qn=qn+shift
                vn=vn+corr
                state=cat(qn+(tau-(av+corr-vn)*self.d)/self.k,av+corr,qn,vn,inn)
                extra=offset
            force=.23*z[:,24:27]-self.grav*m
            # Learned disturbance accounts for motion of the attached body during the next step.
            f=-9.81*m+.6*self.score(h)
            now=cat(inn+g/self.kt,tau+g)
            then=cat(i+g/self.kt,tau0+g)
            hi=torch.maximum(abs(now),abs(then))+.16*z[:,27:39]
            energy=.5*(abs(now)+abs(then))+.1*z[:,39:51]
            tip=p0+torch.bmm(J,qn.unsqueeze(-1)).squeeze(-1)+.002*z[:,51:54]
            yy.append(cat(zero+qn,now[:,:6],vn,now[:,6:],force,hi.abs(),energy.abs(),tip))
            uu.append(zero+u)
            old=u;tau0=tau
        return torch.stack(yy,1).view(b,n,T,54),torch.stack(uu,1).view(b,n,T,6),mass
    def loss(self,pred,y):
        def metric(a,b,s):
            e=(a-b)/s
            return (smooth_l1_loss(e,torch.zeros_like(e),reduction="none")*self.weight).mean()
        # The selected trajectories are [control, change] per program on a common parent.
        err=metric(pred,y,self.scale)
        if self.action:
            d=pred[:,1]-pred[:,0];v=y[:,1]-y[:,0]
            act=metric(d,v,self.sa)
            mix=metric(d[1::2]-d[::2],v[1::2]-v[::2],self.sa)
            err=err+.65*act+.35*mix
        return err
