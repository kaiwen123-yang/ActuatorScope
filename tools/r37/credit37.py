"""Paired action credit through the actual closed rollout, not recorded future commands.

No physical state of the plant enters the graph. The quantizer makes the feedback
input piecewise constant. We differentiate the cost through the recurrent neural
transition at the enacted commands, not through an invented smooth sensor.
"""
from pathlib import Path
import time
import sys
import os
import math
import fcntl

import torch as t
import torch.nn.functional as F
import numpy as np

from base37 import D,TOP,SEEDS,SCALE,UNIT,load,write,sha,get,sign
import intervention37 as task
import learn37 as tr
import feedback37 as fb
import bank37 as bank
import laws37 as laws
import objective37 as base

RUN=task.PATH
FAMILIES=('open','closed','actiononly','nocredit')
EPOCHS=8
COUNT=24
BATCH=512
DEVICE_SCALE=np.array([.08,*SCALE],'f')


def key(mode,seed,family):
    return f'{mode}_{seed}_{family}'


def example(tag,family):
    assert tag in task.SPLITS and family in FAMILIES
    f=task.path(tag)
    assert sha(f)==get(f.with_suffix('.json'))['sha']
    prefix=list(tr.data(tag))
    prefix[5]=prefix[5][:,:4].clone()
    prefix[7]=prefix[7][:,:4].clone()
    x=load(bank.path(tag),'xs','ms','delay')
    reference,correction=task.targets(tag)
    label=load(f,'observations')['observations'][:,int(family!='open')]
    return prefix+[t.from_numpy(np.ascontiguousarray(v,dtype='f'))for v in (
        x['xs'],x['ms'],x['delay'],reference,correction,label)]


def pool(tagset,family):
    out=[]
    for i,k in enumerate(tagset):
        row=example(k,family)
        n=len(row[0])
        if not out:
            out=[t.empty((len(tagset)*n,*a.shape[1:]))for a in row]
        for f,a in zip(out,row):
            f[i*n:(i+1)*n].copy_(a)
    return out


def path(m,state,rx,xs,ms,delay,ref,delta,family,units,scale):
    """Four intervention pairs; same causality in the history and the virtual motor."""
    n,a,L=delta.shape
    state=fb.branch_state(state,a)
    xs,ms,delay,ref=[fb.tiles(v,a) for v in [xs,ms,delay,ref]]
    k=8 if m.separate else 1
    packet=fb.tiles(rx[:,-1]*scale[:3],a)[:,None].expand(-1,k,-1)
    last=delay[:,1,:k]
    correction=delta.flatten(0,1)
    controls=[]
    for j in range(L):
        cmd=ref[:,j,None]
        if j==0 or family!='open':
            cmd=cmd+laws.CONTINUE.p*(cmd-packet[...,0])-laws.CONTINUE.d*packet[...,1]
        u=cmd+correction[:,j,None]
        u=t.maximum(last-laws.CONTINUE.slew,t.minimum(last+laws.CONTINUE.slew,u)).clamp(-.15,.15)
        with t.no_grad():
            current=u[:,None,None,:]if k==8 else u[:,:,None]
            wave,terminal=bank.roll(xs,ms,delay,current)
            xs=terminal[:,0]
            delay=t.stack((delay[:,1],u.expand(-1,8)),1)
        state,v=m.advance_worlds(state,u/.08,wave[:,0,0]/scale)
        packet=(v[...,:3].detach()*scale[:3]/units).round()*units
        controls.append(t.cat((u[...,None]/.08,v),-1))
        last=u
    return t.stack(controls,1).unflatten(0,(n,a))


def bill(y,r):
    q,i,tau=80*y[...,4]-1000*r,1.7*y[...,6],1.5*y[...,5]
    root=lambda z:(z.square().mean(-1)+1.e-10).sqrt()
    return t.stack((root(q),i.abs().amax(-1),root(i),tau.abs().amax(-1),root(tau)),-1)


def objective(m,family,b,scale,unit):
    c,u,rx,e,coords,plan,one,p1,xs,ms,delays,ref,correction,gold=b
    state,prior=m.scan(c,u,rx,e,coords)
    if m.separate:
        mass=m.forecast_weights(state)
        branches=m.scenarios(state,plan)
        out=(branches*mass[:,None,None,:,None]).sum(-2)
    else:
        mass=c.new_ones((len(c),1))
        out=m.roll_open(state,plan)
        branches=out.unsqueeze(-2)
    common,_=base.score(m,(prior,out,branches,mass),one,p1)
    z=path(m,state,rx,xs,ms,delays,ref,correction,family,unit,scale)
    expected=(z*mass[:,None,None,:,None]).sum(-2)
    error=expected-gold
    q=80*error[...,4]
    act=q[:,1:]-q[:,:1]
    response=base.trajectory(act).mean()
    cross=base.trajectory(act[1::2]-act[::2]).mean()
    physical=error[...,1:].abs().mean()
    absolute=q.abs().mean()
    # Final decisions have to work across hypotheses. Never price a synthetic average motor.
    predicted=(bill(z.transpose(2,3),ref[:,None,None])*mass[:,None,:,None]).sum(2)
    actual=bill(gold,ref[:,None])
    p=base.consequences(predicted)/m.units
    a=base.consequences(actual)/m.units
    calibration=F.smooth_l1_loss(p,a,beta=.10)
    signed=(p[...,0]-a[...,0]).abs().mean()
    # Paired intervention in the complete feedback cost, not just the endpoint.
    err=p-a
    control_cross=(err[1::2]-err[::2]).abs().mean()
    risk=(a[...,1:]-p[...,1:]).relu().mean()
    motion=response+.28*absolute+1.4*physical
    credit=.85*calibration+1.4*signed+.45*risk
    interaction=.42*cross+(.0 if family=="nocredit" else .6)*control_cross
    value=.4*common+motion+(.0 if family=='nocredit'else 1.)*credit
    if family!='actiononly':
        value=value+interaction
    return value,t.stack([v.detach()for v in (value,response,cross,absolute,calibration,signed,
                                               control_cross,risk,common)])


def setup(seed):
    tr.setup(seed)
    return (t.tensor(SCALE,device='cuda'),t.tensor(UNIT,device='cuda',dtype=t.float32))


def prepare(m,rows,mode,family,scale,unit):
    micro=256 if mode=='port' else 128
    slots=[a[:micro].cuda() for a in rows]
    def backward():
        with t.autocast('cuda',dtype=t.bfloat16):
            objective0,stats=objective(m,family,slots,scale,unit)
        (objective0*(micro/BATCH)).backward()
        return stats
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):
            m.zero_grad(set_to_none=False)
            backward()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream):
        record=backward()
    pinned=[t.empty_like(a[:micro],pin_memory=True)for a in rows]
    done=t.cuda.Event()
    def run(index,replay=True):
        reports=[]
        for idx in index.split(micro):
            done.synchronize()
            for x,s,y in zip(rows,pinned,slots):
                t.index_select(x,0,idx,out=s)
                y.copy_(s,non_blocking=True)
            done.record()
            if replay:
                graph.replay()
                reports.append(record.clone())
            else:
                reports.append(backward())
        return t.stack(reports).mean(0)
    return run


def parameters(mode,seed):
    return tr.LOGS/(tr.key(mode,seed)+'.pt')


def version():
    return sign(__file__,task.__file__,tr.__file__,tr.model.__file__,base.__file__,fb.__file__,bank.__file__,laws.__file__)


def test(mode,family):
    scale,unit=setup(6100)
    m=tr.model.build(mode).cuda()
    sets=[example(k,family)for k in ('train00','train02')]
    opt=t.optim.AdamW(m.parameters(),lr=.0001,fused=True)
    # Check autonomous controller command against a direct rollout on the same dev law.
    with t.no_grad():
        x=[a[:8].cuda() for a in sets[0]]
        state=m.read(*x[:5])
        v=path(m,state,x[2],*x[8:13],family,unit,scale)
        t.testing.assert_close(v[:,:,0,:,0],x[13][:,:,0,0,None].expand_as(v[:,:,0,:,0]),rtol=0.,atol=2.e-6)
        altered=x[11].clone()
        altered[:,8:]*=-1.
        z=path(m,state,x[2],*x[8:11],altered,x[12],family,unit,scale)
        t.testing.assert_close(v[:,:,:8],z[:,:,:8],rtol=0.,atol=1e-6)
        t.testing.assert_close(v[:,0,0],v[:,5,0],rtol=0.,atol=1e-6)
    engines=[prepare(m,x,mode,family,scale,unit)for x in sets]
    stats=[]
    for i,j in enumerate([0,1,0]):
        ids=t.arange(BATCH)+i*BATCH
        def evaluate(replay):
            m.zero_grad(set_to_none=False)
            score=engines[j](ids,replay)
            grad=t.cat([v.grad.flatten()for v in m.parameters() if v.grad is not None])
            return score,grad
        a,b=evaluate(True)
        r,s=evaluate(False)
        assert t.isfinite(b).all() and t.isfinite(a).all()
        err=float(t.linalg.norm(b-s)/t.linalg.norm(s))
        assert err<.002
        t.testing.assert_close(a,r,rtol=1.e-4,atol=1e-4)
        stats.append(dict(length=len(sets[j][1][0]),grad_error=err,metric_gap=float(abs(a-r).max()),loss=float(a[0])))
        opt.step()
    result=dict(source=version(),name=mode,family=family,stats=stats,
                peak=t.cuda.max_memory_allocated()//2**20)
    write(test_path(mode,family),result)
    print(mode,family,stats,result['peak'],flush=True)


def test_path(mode,family):
    return RUN/f'test_{mode}_{family}.json'


if __name__=='__main__':
    test(*sys.argv[1:])
