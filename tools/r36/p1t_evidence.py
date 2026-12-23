"""Block-end conditional information and continuously carried counterfactual worlds.
Only already-issued commands, received telemetry and model-generated values enter construct().
"""
import sys,os,time,fcntl,json,subprocess as sp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import lfilter
import p1t_beam as beam
from p1t_beam import M,d,D,co
from p1t_data import SCALE
BLOCK=8
OFFSETS=(4,8,14)
PRIOR=np.array([.54,.105,.065,.065,.045,.04,.08,.06],dtype='f')
SENSOR=np.array([.0015,.045,.035])
FEATURES=19
def source():return [co.sha(__file__),*beam.signature()]
def signature(k):return [d.rawsha(k),d.digest('refine',k),d.digest('physical',k),*source()]
def get(k,training=False):
    names=['context','coast','received','supports','branch']
    if training:names+=['target','one','cause']
    raw=d.get('features',k,signature(k),names)
    return tuple(raw[name]for name in names)
def accumulate(x,rate,initial=None):
    if initial is None:return lfilter([1.],[1.,-rate],x,axis=1)
    return lfilter([1.],[1.,-rate],x,axis=1,zi=rate*initial[:,None])[0]
def conditional(rx,y):
    assert y.shape[-3:]==(8,8,3) and rx.shape==y.shape[:3]+(3,)
    innovation=(rx-y[:,:,:,0])/SENSOR
    # Five primary alternatives are conditioned against one another. Joint fits are not
    # additional independent signals and do not enter this projection.
    val=((y[:,:,:,1:6]-y[:,:,:,:1])/SENSOR).transpose(0,1,3,2,4)
    basis=val.reshape(*val.shape[:2],5,24)
    v=innovation.reshape(*val.shape[:2],1,24)
    H=(basis/np.sqrt(1.+(v/3.)**2))@np.concatenate([basis,v],2).swapaxes(2,3)
    moments=accumulate(H,.58)
    G=moments[...,:5];rhs=moments[...,5]
    R=.8
    cov=np.linalg.inv(G+R*np.eye(5))
    direct=G.diagonal(axis1=-2,axis2=-1)
    distinct=(1./cov.diagonal(axis1=-2,axis2=-1)-R).clip(min=0.)
    beta=(cov@rhs[...,None])[...,0]
    signal=beta*np.sqrt(distinct+R)
    ratio=(distinct/(direct+1.e-9)).clip(0.,1.)
    gate=distinct/(distinct+2.)*(.25+.75*np.sqrt(ratio))
    return np.stack((gate,np.log1p(distinct)/6.,np.arcsinh(beta)*.5,np.arcsinh(signal)*.33),-1).astype('f')
def evidence(rx,response,directions,cost,center):
    info=conditional(rx,response)
    base=center[:,None,None,[0,4,5,1,2,13]]
    pos=(directions[...,:6]-base)/[.0085,.11,3.25,80.,.005,5.]
    # Only the measured block just completed may contribute to this likelihood.
    before=cost[:,:,:,0].astype(float);after=cost[:,:,:,1].astype(float)
    signal=-.74*(before-before[:,:,:1])-.26*(after-after[:,:,:1])
    odds=accumulate(np.tanh(signal),.58)*4.5
    logits=odds+np.log(PRIOR)
    prob=np.exp(logits-logits.max(-1,keepdims=True))
    prob/=prob.sum(-1,keepdims=True)
    extra=np.zeros((*cost.shape[:3],4),'f')
    extra[:,:,1:6]=info
    extra[:,:,6:]=info.max(2,keepdims=True)
    aux=np.stack([np.log1p(before),np.log1p(after),np.arcsinh(before-after),
        np.arcsinh(before[:,:,:1]-before),np.arcsinh(after[:,:,:1]-after),
        odds/4.,prob,(directions[...,6]!=0).astype(float),
        (directions[...,6]>=17).astype(float)],-1)
    data=np.concatenate([extra,pos,aux],-1)
    assert data.shape[-1]==FEATURES
    return data.astype('f')
def construct(obs,cal,y):
    assert set(obs)=={'commands','rx','plans'}
    n=len(obs['commands'])
    rx=obs['rx'][:,48:]
    ctx=np.column_stack((2.*cal['normalized']-1.,np.log1p(cal['residual']),np.log1p(cal['score']))).astype('f')
    e=evidence(rx.reshape(n,14,8,3),y['response'],y['directions'],y['loss'],cal['param'])
    prefix=np.concatenate([obs['commands'][:,48:,None]/.08,(y['history']/SCALE).reshape(n,112,48)],-1)
    future=np.concatenate([obs['plans'][...,None]/.08,(y['future']/SCALE).reshape(n,3,8,10,48)],-1)
    return dict(context=ctx,coast=prefix,received=rx/SCALE[:3],supports=e,branch=future)
def controls(a):
    # Hard and soft non-learning references. The initial state is the calibrated first channel.
    w=a['supports'][:,np.array(OFFSETS)-1,:,16]
    np.testing.assert_allclose(w.sum(-1),1.,atol=1e-6)
    x=a['branch'][...,1:].reshape(len(w),3,8,10,8,6)
    best=np.take_along_axis(x,w.argmax(-1)[:,:,None,None,None,None],axis=-2)[...,0,:]
    return dict(anchor=x[...,0,:]*SCALE,selected=best*SCALE,pooled=(x*w[:,:,None,None,:,None]).sum(-2)*SCALE)
def pilot(a,obs,cal,v):
    other={**obs,'rx':obs['rx'].copy()}
    other['rx'][:,115:]*=-3.
    b=construct(other,cal,v)
    np.testing.assert_array_equal(b['supports'][:,:8],a['supports'][:,:8])
    np.testing.assert_array_equal(b['coast'],a['coast'])
    x=v['response'][:80];r=obs['rx'][:80,48:].reshape(80,14,8,3)
    f=np.repeat(x[:,:,:,:1],8,3)
    assert not conditional(r,f).any()
    f[:,:,:,1]=x[:,:,:,1]
    solo=conditional(r,f)[:,-1,0,0]
    f[:,:,:,2]=f[:,:,:,1]
    mix=conditional(r,f)[:,-1,0,0]
    assert solo.mean()>mix.mean()
    co.write(D/'reports'/'evidence_pilot.json',dict(source=source(),single=float(solo.mean()),duplicate=float(mix.mean()),
          common_prior=True,causal=True,groups=80))
def one(tag):
    if d.file('features',tag).with_suffix('.json').exists():get(tag);return
    obs=d.read(tag,['commands','rx','plans'])
    cal=M.read(tag);v=beam.read(tag)
    a=construct(obs,cal,v)
    if tag=='pilot':pilot(a,obs,cal,v)
    if tag=='unseen':
        for field in a.values():np.testing.assert_array_equal(field[::2],field[1::2])
    np.testing.assert_array_equal(a['branch'][:,:,1,:2],a['branch'][:,:,3,:2])
    # Supervised arrays are opened only after visible tensors have been built.
    gold=d.read(tag,['truth','params','history'])
    labels=d.labels(gold['params'])[:,7::8]
    a.update(target=gold['truth']/SCALE,one=gold['history'][:,48:]/SCALE,cause=labels)
    assert all(v.dtype==np.float32 and np.max(abs(v))<200. for v in a.values())
    d.save('features',tag,signature(tag),**a)
    print('FEATURES',tag,len(labels),time.strftime('%T'),flush=True)
def build(tag):
    f=d.file('physical',tag).with_suffix('.json')
    while not f.exists():
        if 'follow'not in sys.argv or (sp.run(['tmux','has-session','-t','as-p1tbeam'],capture_output=True).returncode and not f.exists()):raise RuntimeError(tag)
        time.sleep(6)
    one(tag)
def main():
    co.verify()
    with (D/'state'/'pack.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(int(os.getenv('T_WORKERS','6')))as pool:list(pool.map(build,M.order()))
        co.write(D/'state'/'pack.json',dict(source=source(),hashes={k:d.digest('features',k)for k in M.order()}))
if __name__=='__main__':main()
