"""Controller development with a persistent residual feedback policy.
Only the chosen first command goes to the simulated plant. No physical I/O.
"""
import numpy as np
import torch as t

import bank37 as bank
import feedback37 as fb
import mpc37 as ctrl
import interval37 as interval
import query_state37 as query
import query_fit37 as fit
from base37 import SCALE


def model(name,seed):
    if name in query.NAMES:
        return fit.acquire(name,seed)
    if name in ('normal','uniform','flush'):
        return query.Query(name,ctrl.loadnet('port',seed)).cuda().eval()
    return ctrl.loadnet(name,seed)


def state_at_decision(net,cal,u,r):
    """Start before the last 1–8 readings. The port receives each real packet once.
    A scratch physical refit affects this decision only. No open or future plan is an input.
    """
    cad=query.cad
    k=(u.shape[1]-49)%8+1
    base=bank.observe(cal,u[:,:-k],r[:,:-k])
    fresh=cad.partial(cal,u,r)
    signal,end=bank.roll(bank.tensor(base['xs']),bank.tensor(base['ms']),
                         bank.tensor(base['delay']),bank.tensor(u[:,None,-k:]))
    age=np.concatenate((u[:,-k:,None].astype('f')/.08,
               (signal[:,0].cpu().numpy()/SCALE).reshape(len(u),k,48)),-1)
    _,held=query.first.held_out(cal,u,r,{'seen':age,'evidence':base['evidence']})
    material={i:base[i]for i in ('context','coast','rx','taps','evidence')}
    material.update(seen=age,sensor=r[:,-k:].astype('f')/SCALE[:3],held=held,
                    last=fresh['e'],coords=fresh['t'])
    raw=query.prefix(net.port,fb.tensor_bank(material))
    state,mass=net.assimilate(raw)
    xs=t.stack((end[:,0],bank.tensor(fresh['xs'])),1)
    ms=t.stack((bank.tensor(base['ms']),bank.tensor(fresh['ms'])),1)
    return state,mass,xs,ms,bank.tensor(fresh['delay'])


class TwoClocks:
    def __init__(self,m,data,idx):
        self.model=m
        self.commands=data['cmd'][idx].copy()
        self.rx=data['packet'][idx].copy()
        self.cal={k[4:]:v[idx]for k,v in data.items() if k.startswith('fit_')}
        self.prepare()

    def prepare(self):
        self.state,self.mass,self.xs,self.ms,self.delay=state_at_decision(
                            self.model,self.cal,self.commands,self.rx)
        self.packet=bank.tensor(self.rx[:,-1])

    def read(self,command,actual):
        self.commands=np.column_stack((self.commands,command))
        self.rx=np.concatenate((self.rx,actual[:,None]),1)
        self.prepare()

    def preview(self,target,corrections):
        n,k,h=corrections.shape
        state=query.Query.tile(self.state,k)
        tile=lambda v:v[:,None].expand(-1,k,-1,*v.shape[2:]).flatten(0,2)
        path=fb.closed('port',self.model.port,state,tile(self.xs),tile(self.ms),
                fb.tiles(self.delay,k*2),fb.tiles(self.packet,k*2),fb.tiles(target,k*2),
                ctrl.params(n*k*2,target.device),corrections.flatten(0,1).repeat_interleave(2,0))
        return path.unflatten(0,(n,k,2)).flatten(2,3),self.mass.flatten(1)

    def burden(self,y):
        n,k,g,h,c=y.shape
        assert g==16 and c==7
        # Two blocks of eight use the identical physical interval quadrature as C6.
        p=y.unflatten(2,(2,8)).transpose(1,2).flatten(0,1)
        cmd=p[...,0].transpose(2,3).contiguous()
        xs,ms=self.xs.flatten(0,1),self.ms.flatten(0,1)
        delay=fb.tiles(self.delay,2)
        physical,_=bank.roll(xs,ms,delay,cmd)
        diff=p[...,5:7].transpose(2,3)-physical[...,4:6]
        est=interval.quadrature(xs,ms,delay,cmd,diff,7,4)
        change=(est-est[:,:1]).amax(3)
        value=change*self.mass.flatten(0,1)[:,None,:,None]
        return value.sum(2).unflatten(0,(n,2)).sum(1)


def observe(name,net,data,index):
    if isinstance(net,query.Query):
        return TwoClocks(net,data,index)
    return ctrl.Observer(name,net,data,index)


# Fifteen edits, plus the unmodified dev law and the previous policy suffix.
# At t=0 the suffix equals dev. Both comparators have exactly the same redundancy.
KNOTS=(
    (-.04,0.,0.),(.04,0.,0.),(-.18,0.,0.),(.18,0.,0.),
    (-.62,0.,0.),(.62,0.,0.),(-.7,.25,0.),(.7,-.25,0.),
    (0.,-.35,.12),(0.,.35,-.12),(-.22,-.36,.25),(.22,.36,-.25),
    (-.12,.24,-.14),(.12,-.24,.14),(0.,0.,0.)
)
RULES=('restart','retain','restart_dense','retain_dense')


def proposals(before,target,incumbent):
    n,h=target.shape
    a=target.new_tensor(KNOTS)[None].expand(n,-1,-1).clone()
    # Last candidate points toward the reference with a braking tail.
    first,raw,lo,hi=before
    side=(target[:,0]-first).sign()
    a[:,-1,0]=.36*side
    a[:,-1,1]=-.21*side
    a[:,-1,2]=.11*side
    edits=ctrl.shape(before,target,a,'shape')
    return t.cat([target.new_zeros(n,1,h),incumbent[:,None],edits],1)


def plan(obs,target,rule,incumbent):
    """The comparator is the sole difference between restart and retain on a common history."""
    assert rule in RULES
    n,h=target.shape
    before=ctrl.base_action(obs,target)
    offsets=proposals(before,target,incumbent)
    retain=rule.startswith('retain')
    use_dense=rule.endswith('dense')
    # Slot zero is always the comparator, used also by the dense integral.
    order=t.arange(17,device=target.device)
    if retain:
        order[:2]=order[:2].flip(0)
    candidate=offsets[:,order]
    y,weight=obs.preview(target,candidate)
    delta,low=ctrl.candidate_scores(y,weight,target)
    burden=delta[...,1:]
    if use_dense:
        extra=obs.burden(y) if isinstance(obs,TwoClocks) else interval.burdens(obs,y,weight)
        burden=t.maximum(burden,extra)
    value=t.cat([delta[...,:1],burden],-1)
    selected,_=ctrl.choose(value)
    index=t.arange(n,device=target.device)
    actual=order[selected]
    take=y[index,selected]
    unchanged=y[:,1 if retain else 0]
    sent=take[:,0,0,0]
    diff=(take[...,0]-unchanged[...,0]).abs().amax(1)>1.e-7
    phase=t.where(diff.any(-1),diff.float().argmax(-1)+1,0)
    mismatch=(take[:,:,0,0]-sent[:,None]).abs().amax(1)
    report=t.stack([sent,unchanged[:,0,0,0],actual.float(),phase.float(),
             value[index,selected,0],delta[index,selected,0],low[index,selected,0],mismatch,
             delta[index,selected,1:].amax(-1),burden[index,selected].amax(-1)],1)
    extra=t.cat([delta[index,selected],burden[index,selected],
            delta[:,1],weight.max(1).values[:,None]],1)
    return report,offsets[index,actual],extra
