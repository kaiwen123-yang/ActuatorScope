"""Frame-resolved, causal effort prediction. B4 state and motion are fixed in all versions."""
import math
import sys
import time
import numpy as np
import torch as t
from torch import nn

from base37 import D,TOP,SEEDS,get,load,save,sha,write,sign
import burden_features37 as features
from burden_features37 import ROOT,DEV,TEST,FIT
from learn37 import artifact,setup

VARIANTS=('paired','action','absolute','packet')
BATCH=512
EPOCHS=20
NAMES=('current','shaft','ip','ir','tp','tr')


def raw(x):
    return t.cat((x[...,6:7],x[...,5:6],x[...,14:18]),-1)


def totals(y):
    # Last axes are intervals and signed endpoint current / torque,
    # peak and RMS current, peak and RMS torque.
    high=features.totals(y[...,2:])
    end=y[...,:2]
    sample=t.stack((end.abs().amax(-2),end.square().mean(-2).sqrt()),-1).flatten(-2)
    return t.cat((sample,high),-1)


def differences(x):
    return x-x[:,:1]


class Effort(nn.Module):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        units=[.08,.08,3.,1.7,.08,1.5,1.7]
        limits=[1.7,1.7,1.5,1.5]
        self.register_buffer('scale',t.tensor([*units,*units,*limits,*limits,*limits,
                                        .08,3.,1.7,.08,*([.25]*16)]))
        self.register_buffer('channel',t.tensor([.23,.18,.21,.16,.15,.11]))
        self.register_buffer('cost',t.tensor([.22,.14,.14,.09]*2))
        self.embedding=nn.Sequential(nn.Linear(46,128),nn.SiLU(),nn.Linear(128,96))
        self.memory=nn.GRU(96,112,num_layers=2,batch_first=True)
        self.output=nn.Sequential(nn.Linear(208,96),nn.SiLU(),nn.Linear(96,6))
        with t.no_grad():
            self.output[-1].weight.mul_(.025)
            self.output[-1].bias.zero_()

    def forward(self,x):
        if self.variant=='packet':
            x=t.cat([x[...,:14],t.zeros_like(x[...,14:26]),x[...,26:]],-1)
        y=raw(x)
        u=(x/self.scale).flatten(0,1)
        incoming=self.embedding(u)
        z,_=self.memory(incoming)
        delta=self.output(t.cat((z,incoming),-1)).unflatten(0,x.shape[:2]).tanh()
        hi,spread,energy=delta.split(2,-1)
        end=y[...,:2]
        anchor=y[...,2::2]
        amount=y[...,3::2]
        if self.variant=='packet':
            anchor=amount=end.abs()
        slack=(anchor-t.maximum(end.abs(),amount)).clamp_min(0.)
        next_end=end+.36*hi
        level=(amount+.26*energy).abs()
        peak=t.maximum(next_end.abs(),level)+(slack+.18*spread).abs()
        return t.cat((next_end,t.stack([peak,level],-1).flatten(-2)),-1)


def loss(net,x,y):
    pred=net(x)
    frame=(pred-y)/net.channel
    z=(totals(pred)-totals(y))/net.cost
    action=differences(z)[:,1:]
    interaction=action[1::2]-action[::2]
    branch=differences(frame)[:,1:]
    def norm(v):
        return (v.square()+.0004).sqrt().mean()
    one=norm(frame)+.75*norm(z)
    effect=norm(action)+.3*norm(branch)
    paired=norm(interaction)+.3*norm(branch[1::2]-branch[::2])
    total=one
    if net.variant!='absolute':
        total=total+1.15*effect
    if net.variant in ('paired','packet'):
        total=total+.62*paired
    return total,t.stack([v.detach()for v in (total,one,effect,paired)])


def material(seed,k):
    f=features.file(seed,k)
    z=ROOT/'teacher'/f'{k}.npz'
    assert k in DEV and sha(f)==get(f.with_suffix('.json'))['sha']
    assert sha(z)==get(z.with_suffix('.json'))['sha']
    x=load(f,'features')['features']
    y=load(z,'labels')['labels']
    assert y.shape[:3]==x.shape[:3] and x.shape[1:]==(5,10,46)
    return tuple(t.from_numpy(v).cuda()for v in (x,y))


def source():
    return sign(__file__,features.__file__,features.data.__file__)


def recipe(seed,variant):
    return dict(model=variant,seed=seed,source=source(),batch=BATCH,epochs=EPOCHS,actions=list(FIT),
        parent=sha(features.fit.model_path('full',seed)),files={k:[get(features.file(seed,k).with_suffix('.json'))['sha'],
                  get(ROOT/'teacher'/f'{k}.json')['sha']] for k in DEV})


def model_path(seed,variant):
    return ROOT/'models'/f'{variant}_{seed}.pt'


def network(seed,variant):
    f=model_path(seed,variant)
    r=get(f.with_suffix('.json'))
    assert sha(f)==r['sha'] and r['recipe']==recipe(seed,variant)
    v=t.load(f,map_location='cpu',weights_only=True)
    assert v['recipe']==r['recipe']and v['curve']==r['curve']
    m=Effort(variant)
    m.load_state_dict(v['weights'])
    return m.cuda().eval()


@t.no_grad()
def check(m,x,y):
    a=m(x)
    z=x.clone()
    z[:,:,5:]*=-.4
    b=m(z)
    t.testing.assert_close(a[:,:,:5],b[:,:,:5],atol=1.e-6,rtol=1.e-6)
    order=[0,3,4,1,2]
    t.testing.assert_close(m(x[:,order]),a[:,order],atol=1.e-5,rtol=1.e-5)
    assert t.isfinite(a).all() and (a[...,2::2]>=a[...,:2].abs()).all()
    assert (a[...,2::2]>=a[...,3::2]).all() and (a[...,3::2]>=0).all()
    assert (a[:,:,5:]-b[:,:,5:]).abs().max()>.01
    return dict(early=float(abs(a[:,:,:5]-b[:,:,:5]).max()),ordering=True,physical=True)


def pilot():
    setup(6101)
    x,y=material(6101,'demo')
    data={}
    for k in VARIANTS:
        m=Effort(k).cuda()
        l,parts=loss(m,x,y)
        l.backward()
        g=t.cat([v.grad.flatten()for v in m.parameters()])
        assert t.isfinite(g).all() and g.norm()>0
        data[k]=dict(gradient=float(g.norm()),params=g.numel(),**check(m,x,y))
    write(ROOT/'pilot.json',dict(versions=data,source=source(),histories=len(x)))
    print(data,flush=True)


def fit(seed,variant):
    setup(seed)
    net=Effort(variant).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.008,fused=True)
    f=model_path(seed,variant)
    f.parent.mkdir(exist_ok=True,parents=True)
    state=f.with_suffix('.resume')
    spec=recipe(seed,variant)
    assert get(ROOT/'pilot.json')['source']==source()
    if f.with_suffix('.json').exists():
        network(seed,variant)
        return
    curve=[]
    if state.exists():
        prev=t.load(state,map_location='cpu',weights_only=True)
        assert prev['recipe']==spec
        net.load_state_dict(prev['weights'])
        opt.load_state_dict(prev['optimizer'])
        curve=prev['curve']
    x,y=(t.cat(v)for v in zip(*(material(seed,k)for k in features.data.TRAIN)))
    dev=material(seed,'validation')
    batches=len(x)//BATCH
    assert len(x)==24576 and batches==48
    start=time.perf_counter()
    offset=curve[-1]['seconds']if curve else 0.
    for e in range(len(curve),EPOCHS):
        rng=np.random.default_rng([seed,e,37159])
        indexes=2*rng.permutation(len(x)//2).reshape(-1,BATCH//2,1)+np.arange(2)
        assert np.array_equal(np.sort(indexes.ravel()),np.arange(len(x)))
        reports=[]
        for step,idx in enumerate(t.tensor(indexes.reshape(-1,BATCH),device='cuda')):
            n=e*batches+step
            opt.param_groups[0]['lr']=.0008*min(1.,(n+1)/48.)*(.04+.48*(1+math.cos(math.pi*n/(batches*EPOCHS))))
            net.zero_grad(set_to_none=True)
            scalar,values=loss(net,x.index_select(0,idx),y.index_select(0,idx))
            scalar.backward()
            grad=t.nn.utils.clip_grad_norm_(net.parameters(),1.5,foreach=True)
            opt.step()
            reports.append(t.cat((values,grad[None])))
        train=t.stack(reports)
        assert t.isfinite(train).all()and train[:,-1].min()>0.
        with t.no_grad():
            val=loss(net,*dev)[1]
        assert t.isfinite(val).all()
        curve.append(dict(epoch=e+1,train=train.mean(0).tolist(),valid=val.tolist(),
                     seconds=offset+time.perf_counter()-start,peak=t.cuda.max_memory_allocated()//2**20))
        print(seed,variant,'epoch',e+1,'seconds',round(curve[-1]['seconds'],1),'dev',*np.round(val.tolist(),4),flush=True)
        artifact(state,dict(recipe=spec,curve=curve,weights=net.state_dict(),optimizer=opt.state_dict(),
                 steps=(e+1)*batches,parameters=sum(p.numel()for p in net.parameters())))
    assert recipe(seed,variant)==spec
    info=t.load(state,map_location='cpu',weights_only=True)
    info.pop('optimizer')
    info['tests']=check(net,*[v[:32]for v in dev])
    artifact(f,info)
    info.pop('weights')
    write(f.with_suffix('.json'),dict(**info,sha=sha(f)))
    network(seed,variant)


if __name__=='__main__':
    if sys.argv[1]=='pilot':
        pilot()
    else:
        fit(int(sys.argv[2]),sys.argv[1])
