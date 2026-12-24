"""Receding reference shaping in simulation, common feedback law and equal query counts."""
import time
import numpy as np
import torch as t

from base37 import SCALE, UNIT
import feedback37 as fb
import bank37 as bank
import laws37 as laws

DEV=laws.CONTINUE
WINDOW=10
EPS=1.e-7


def params(n,device):
    return laws.config([DEV],device).expand(n,-1)


def loadnet(name,seed):
    if name in ('anchor','map','pooled','cloud','joint','equal','gru'):
        return fb.legacy(name,seed)
    import learn37 as tr
    return tr.load_model(tr.key(name,seed))


class Observer:
    """Only an actual packet may enter the observer. Planning operates on copies."""
    def __init__(self,name,model,data,index):
        self.name,self.model=name,model
        self.commands=data['cmd'][index].copy()
        self.rx=data['packet'][index].copy()
        self.cal={k[4:]:v[index]for k,v in data.items() if k.startswith('fit_')}
        self.scale=t.tensor(SCALE,device='cuda')
        self.reset({k:data[k][index] for k in ('context','coast','rx','evidence','taps','xs','ms','delay')})

    def reset(self,b):
        data=fb.tensor_bank(b)
        self.state=fb.history(self.model,data)
        self.xs,self.ms,self.delay=(data[k]for k in ('xs','ms','delay'))
        self.packet=bank.tensor(self.rx[:,-1])

    def read(self,command,actual):
        """Reference observation update, full re-fit at each completed block.

        Replaying the prefix replaces the old estimate and does not count evidence twice.
        """
        self.commands=np.column_stack((self.commands,command))
        self.rx=np.concatenate((self.rx,actual[:,None]),1)
        if (self.commands.shape[1]-48)%8==0:
            self.reset(bank.observe(self.cal,self.commands,self.rx))
            return
        u=bank.tensor(command)[:,None]
        m=self.model
        if fb.multiple(self.name,m):
            u=u.expand(-1,8)
        self.state,self.xs,self.delay,y=fb.one_step(self.name,m,self.state,self.xs,self.ms,self.delay,
                                                  u,self.scale)
        self.packet=bank.tensor(actual)
        if m is None:
            return
        obs=self.packet/self.scale[:3]
        if hasattr(m,'receive'):
            self.state=m.receive(self.state,obs,y/self.scale)
        elif getattr(m,'mode','')!='gru' and hasattr(m,'observe'):
            self.state=m.observe(self.state,obs,y[:,0]/self.scale)
        else:
            notice=self.state[-2].clone()
            notice[:,:3]=obs
            notice[:,3]=1.
            self.state=(*self.state[:-2],notice,self.state[-1])

    def preview(self,target,corrections):
        n,k,h=corrections.shape
        clone=lambda x:fb.tiles(x,k)
        state=fb.branch_state(self.state,k)
        y=fb.closed(self.name,self.model,state,clone(self.xs),clone(self.ms),clone(self.delay),
                    clone(self.packet),clone(target),params(n*k,target.device),corrections.flatten(0,1))
        mass=fb.weights(self.name,self.model,self.state)
        if y.shape[1]==1:
            mass=t.ones_like(mass[:,:1])
        return y.unflatten(0,(n,k)),mass


def base_action(observer,target):
    packet=observer.packet
    prev=observer.delay[:,1,0]
    ref=target[:,0]
    p=params(len(prev),prev.device)
    cmd,_=laws.action(packet,ref,t.zeros_like(prev),prev,p)
    raw=ref+DEV.p*(ref-packet[:,0])-DEV.d*packet[:,1]
    lo=(prev-DEV.slew).clamp_min(-.15)
    hi=(prev+DEV.slew).clamp_max(.15)
    return cmd,raw,lo,hi


def shape(before,target,scale,kind):
    """Map bounded coordinates to actual first command; later offsets are relative to live feedback."""
    cmd,raw,lo,hi=before
    n,k,_=scale.shape
    value=scale[...,0]
    first=t.where(value<0,value*(cmd-lo)[:,None],value*(hi-cmd)[:,None])
    x=t.arange(target.shape[1],device=target.device,dtype=target.dtype)
    if kind=='pulse':
        series=first[:,:,None]*(x==0)
    else:
        # Piecewise-linear residual, knots at samples 0, 3, 7, with decay by sample 9.
        a=(1.-x/3.).clamp_min(0)
        b=t.minimum(x/3.,(7.-x)/4.).clamp(0.,1.)
        c=t.minimum((x-3.)/4.,(9.-x)/2.).clamp(0.,1.)
        series=first[...,None]*a+.035*(scale[...,1:2]*b+scale[...,2:3]*c)
    # At step zero, respect the common slew cap even if the unconstrained law saturated.
    series[:,:,0]+= (cmd-raw)[:,None]
    return series


def candidate_scores(trajectory,weights,ref):
    """Explicit physical differences, without a likelihood bonus in the tracking score."""
    # N x candidate x support x time x (u,angle,speed,packet-current,q,tau,current).
    q,torque,i=trajectory[...,4],trajectory[...,5],trajectory[...,6]
    rms=lambda x:x.square().mean(-1).clamp_min(1.e-15).sqrt()
    raw=t.stack([1000*rms(q-ref[:,None,None]),i.abs().amax(-1),rms(i),
                 torque.abs().amax(-1),rms(torque)],-1)
    differences=raw-raw[:,:1]
    deltas=t.cat((-differences[...,:1],differences[...,1:]),-1)
    mu=(weights[:,None,:,None]*deltas).sum(2)
    worst=t.cat((deltas[...,:1].amin(2),deltas[...,1:].amax(2)),-1)
    return mu,worst


def choose(diff,allowance=0.,value_margin=.01):
    good=(diff[...,1:]<=EPS+allowance).all(-1)&(diff[...,0]>value_margin)
    rank=t.where(good,diff[...,0],-t.inf)
    rank[:,0]=0.
    return rank.argmax(1),rank


def plan(observer,target,method='shape',decision='mean',allowance=0.,margin=.01):
    n,h=target.shape
    before=base_action(observer,target)
    cmd,raw,lo,hi=before
    idx=t.arange(n,device=cmd.device)
    # 17 rollouts per controller decision, two rounds only in the continuous-shape variant.
    if method=='pulse':
        v=cmd.new_tensor([0.,-.04,.04,-.10,.10,-.18,.18,-.3,.3,-.45,.45,-.62,.62,-.82,.82,-1.,1.])
        a=v[None,:,None].expand(n,-1,3)
    elif method in ('shape','grid'):
        a=cmd.new_tensor([[0,0,0],[-.18,0,0],[.18,0,0],[-.7,.25,0],[.7,-.25,0],
                          [0.,-.35,.12],[0.,.35,-.12],[-.22,-.36,.25],[.22,.36,-.25]])[None].expand(n,-1,-1)
    else:
        raise ValueError(method)
    u=shape(before,target,a,method)
    paths,mass=observer.preview(target,u)
    mu,worst=candidate_scores(paths,mass,target)
    def value(x,w):
        if decision=='worst':
            return w
        if decision=='mean':
            return x
        if decision=='tracking':
            return t.cat((x[...,:1],t.zeros_like(x[...,1:])),2)
        raise ValueError(decision)
    if method!='pulse':
        # Refine around a continuous objective-weighted center of feasible improvements.
        s=value(mu,worst)
        _,rank=choose(s,allowance,margin)
        weight=(rank/.55).softmax(1)
        center=(weight[...,None]*a).sum(1)
        # No feasible edit in round one leads to local probes around zero.
        step=cmd.new_tensor([[0.,0.,0.],[-.075,0.,0.],[.075,0.,0.],
                              [0.,-.085,0.],[0.,.085,0.],[0.,0.,-.10],
                              [0.,0.,.10],[-.08,.055,-.025]])
        b=(center[:,None]+step[None]).clamp(-1.,1.)
        if method=='grid':
            b=step[None].expand(n,-1,-1)
        add=shape(before,target,b,method)
        extra,_=observer.preview(target,add)
        paths=t.cat((paths,extra),1)
        mu,worst=candidate_scores(paths,mass,target)
    used=value(mu,worst)
    selection,_=choose(used,allowance,margin)
    first=paths[idx,selection,0,0,0]
    mismatch=(paths[idx,selection,:,0,0]-first[:,None]).abs().amax(1)
    plan=paths[idx,selection]
    difference=(plan[...,0]-paths[:,0,...,0]).abs().amax(1)>1.e-7
    changed=difference.any(-1)
    phase=t.where(changed,difference.float().argmax(-1)+1,0)
    summary=t.stack([first,cmd,selection.float(),phase.float(),used[idx,selection,0],
                     mu[idx,selection,0],worst[idx,selection,0],mismatch,
                     mu[idx,selection,1:].amax(-1),worst[idx,selection,1:].amax(-1)],1)
    return summary
