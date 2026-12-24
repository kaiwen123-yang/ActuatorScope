"""Matched B6 objectives and gradient verification. Cached posteriors never include labels."""
import math
import sys
import numpy as np
import torch as t

from base37 import D,SCALE,SEEDS,sha,get,write,load,sign
import moment37 as mod
import moment_inputs37 as data
from moment_inputs37 import ROOT,tr,STATE,bank
import objective37 as loss

BATCH=512
MICRO=128
EPOCHS=12


def version():
    return sign(__file__,mod.__file__,mod.base.__file__,data.__file__,loss.__file__)


def fields(tag,seed):
    assert tag in data.GROUPS
    x=data.check(tag,seed)
    labels=data.check(tag,0)
    assert x['bank']==labels['bank']==sha(bank.path(tag))
    b=load(data.files(tag,seed))
    b.update(load(bank.path(tag),'plans'))
    truth=data.im.draw.basic_paths(tag)[1]
    assert sha(truth)==labels['teacher']
    b['gold']=load(truth,'truth')['truth']/SCALE
    z=load(data.files(tag,0))
    b['physical']=z['physical']/np.array([3.,1.5],'f')
    b['extra']=z['extra']/np.array([3.,1.5],'f')
    assert b['j'].min()>0
    return {k:t.from_numpy(np.ascontiguousarray(v,dtype='f'))for k,v in b.items()}


def visible(b):
    return tuple(b[k] for k in STATE),b['plans']


def objective(m,b):
    y,worlds,weight,d=m(*visible(b))
    empty=y[:,:1,0,:]*0.
    base,record=loss.score(m,(empty,y,worlds,weight),empty,b['gold'])
    mean=((d+b['physical'])*weight[:,None,None,:,None]).sum(3)
    velocity,shaft=(mean-b['extra']).abs().mean((0,1,2)).unbind(-1)
    supplementary=velocity*3.+shaft*1.5
    # Optimize a repeated command response and a single-arm position RMS.
    one=loss.trajectory(80.*(y[...,3]-b['gold'][...,3])).mean()
    total=base+.44*one
    if m.variant!='nolabel':
        total=total+.48*supplementary
    report=t.stack([total.detach(),record[1],record[2],one.detach(),record[3],
                    record[5],record[6],velocity.detach()*3.,shaft.detach()*1.5])
    return total,report


def setup(variant,seed):
    tr.setup(seed)
    port=tr.load_model(tr.key('port',seed))
    net=mod.Moment(port,variant).cuda()
    params=[v for v in net.parameters()if v.requires_grad]
    adam=t.optim.AdamW(params,lr=.00050,weight_decay=.008,fused=True)
    return net,params,adam


def capture(net,source):
    x={k:a[:MICRO].cuda()for k,a in source.items()}
    def backward():
        with t.autocast('cuda',dtype=t.bfloat16):
            scalar,stats=objective(net,x)
        (scalar*(MICRO/BATCH)).backward()
        return stats
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):
            net.zero_grad(set_to_none=False)
            backward()
    t.cuda.current_stream().wait_stream(stream)
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=stream):
        result=backward()
    staging={k:t.empty_like(v[:MICRO],pin_memory=True)for k,v in source.items()}
    event=t.cuda.Event()
    def step(batch,compiled=True):
        out=[]
        assert len(batch)==BATCH
        for ix in batch.split(MICRO):
            event.synchronize()
            for k in x:
                t.index_select(source[k],0,ix,out=staging[k])
                x[k].copy_(staging[k],non_blocking=True)
            event.record()
            if compiled:
                g.replay()
                out.append(result.clone())
            else:
                out.append(backward())
        return t.stack(out).mean(0)
    return step


@t.no_grad()
def check(net,sample):
    b={k:v[:32].cuda()for k,v in sample.items()}
    initial,plan=visible(b)
    y,v,w,d=net(initial,plan)
    assert all(t.isfinite(x).all()for x in (y,v,w,d))
    t.testing.assert_close(w,net.port.forecast_weights(initial),rtol=0.,atol=0.)
    other={k:(v*0.+2 if k in ('gold','physical','extra')else v)for k,v in b.items()}
    other['plans']=plan.clone()
    other['plans'][:,:,4:]*=-.63
    a=net(*visible(other))
    for orig,alt in [(y,a[0]),(v,a[1]),(d,a[3])]:
        t.testing.assert_close(orig[:,:,:4],alt[:,:,:4],atol=0.,rtol=0.)
    order=[3,0,7,1,2,4,6,5]
    shuffled=net(initial,plan[:,order])[0]
    t.testing.assert_close(shuffled,y[:,order],atol=2.e-5,rtol=1.e-5)
    state=net.init(initial)
    results=[]
    cmd,ref=mod.base.standardize(plan[:,0])
    for k in range(10):
        state,p=net.advance_worlds(state,cmd[:,k],ref[:,k])
        results.append((p*w[...,None]).sum(1))
    reload=t.stack(results,1)
    t.testing.assert_close(reload,y[:,0],atol=.0004,rtol=.0003)
    return dict(prefix=float((y[:,:,:4]-a[0][:,:,:4]).abs().max()),isolated=True,
                restart=float(abs(reload-y[:,0]).max()),records=len(y))


def mechanics_test():
    rng=np.random.default_rng(3700080)
    coeff=t.tensor(rng.normal(size=(32,3)),dtype=t.float64)
    at=t.tensor(rng.uniform(.7,1.,32))
    # Exact quadrature through degree three in this test.
    mid=at[:,None]*(1.+t.tensor([-1.,1.],dtype=t.float64)/math.sqrt(3.))/2
    f=coeff[:,0:1]+coeff[:,1:2]*(2.*mid-1.)+coeff[:,2:]*(6.*mid**2-6.*mid+1.)
    _,p,q=mod.polynomial(coeff,at)
    t.testing.assert_close(p,at*f.mean(1),atol=2e-14,rtol=0.)
    t.testing.assert_close(q,2*at*((at[:,None]-mid)*f).mean(1),atol=2e-14,rtol=0.)
    # Isolate an internal torque at the physical endpoint.
    signal=t.zeros((32,10),dtype=t.float64)
    signal[:,3:6]=coeff
    signal[:,-1]=30.
    j=t.tensor(rng.uniform(.003,.0215,32))
    a,v,r,w,*_=mod.increments(signal,j,'moment')
    assert (a.abs().max()>.001)and(v.abs().max()>.001)
    dv=(v*.00145+w*j).abs().max()
    dx=(a*.00145+r*j).abs().max()
    assert max(dv,dx)<2e-15
    return dict(momentum=float(3*dv),displacement=float(.08*dx),
            integral=float((p-at*f.mean(1)).abs().max()))


def pilot(version_name):
    mech=mechanics_test()
    net,params,opt=setup(version_name,6101)
    sample=fields('train00',6101)
    operation=capture(net,sample)
    gradients=[]
    for r in range(3):
        indexes=t.arange(BATCH)+r*BATCH
        def step(flag):
            net.zero_grad(set_to_none=False)
            value=operation(indexes,flag)
            assert all(p.grad is None for p in net.port.parameters())
            g=t.cat([p.grad.flatten()for p in params])
            assert t.isfinite(g).all() and t.linalg.vector_norm(g)>0
            return value,g
        x,a=step(True)
        y,b=step(False)
        t.testing.assert_close(x,y,atol=1.e-4,rtol=1.e-4)
        gap=float(t.linalg.vector_norm(a-b)/t.linalg.vector_norm(b))
        assert gap<.004
        gradients.append(gap)
        opt.step()
    rec=dict(mechanics=mech,gradient=gradients,causal=check(net,sample),source=version(),
             parameters=sum(p.numel()for p in params),peak_mib=t.cuda.max_memory_allocated()//2**20)
    print(version_name,rec,flush=True)
    write(ROOT/f'pilot_{version_name}.json',rec)


if __name__=='__main__':
    pilot(sys.argv[1])
