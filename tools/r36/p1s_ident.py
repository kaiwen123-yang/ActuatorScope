"""Causal directional information, independent of teacher parameters or future plans."""
import fcntl,json,time,sys,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import lfilter
import p1r_filter as legacy
import p1s_data as d
import p1s_world as world
from p1s_data import co,D,START,CUTS,SCALE
OFFSETS=tuple(c-START for c in CUTS)
DECAY=.89
RIDGE=.25
CHANNEL=legacy.SENSOR
def sign():return [co.sha(__file__),co.sha(legacy.__file__),*world.signature()]
def information(discrepancy,derivative,previous=None):
    # S: one calibrated short replay, 8 symmetric perturbations, 3 sensor channels.
    # Project each direction against all seven others, including timing & state uncertainty.
    nu=discrepancy.astype(float)/CHANNEL
    S=derivative.astype(float)/CHANNEL
    assert nu.shape==S.shape[:2]+(3,)and S.shape[-2:]==(8,3)
    # Bounded influence of large residuals, without suppressing excitation entirely.
    W=(1.+(nu/4.)**2)**(-.5)
    moments=(S*W[:,:,None])@np.concatenate([S,nu[:,:,None]],2).swapaxes(-2,-1)
    if previous is None:previous=np.zeros_like(moments[:,0])
    Q,_=lfilter([1.],[1.,-DECAY],moments,axis=1,zi=DECAY*previous[:,None])
    G=Q[...,:8]
    b=Q[...,8]
    inv=np.linalg.inv(G+RIDGE*np.eye(8))
    I=np.maximum(0.,1./inv.diagonal(axis1=-2,axis2=-1)-RIDGE)
    projection=(inv@b[...,None])[...,0]
    direct=G.diagonal(axis1=-2,axis2=-1).clip(min=0.)
    fraction=(I/(direct+1.e-10)).clip(0.,1.)
    score=projection*np.sqrt(I+RIDGE)
    # A direction with no sensitivity has no authority. Ridge is a numerical scale, not evidence.
    quality=(I/(I+1.))*(.20+.80*np.sqrt(fraction))
    features=np.stack([quality,np.log1p(I)/6.,np.arcsinh(projection)/2.,np.arcsinh(score)/3.],-1)
    return features.astype('f'),Q[:,-1]
def collapse(u,worlds,prob,inertia):
    prob=np.broadcast_to(prob,(*u.shape,8))
    center=(prob[...,None]*worlds).sum(-2)
    dispersion=np.sqrt((prob[...,None]*(worlds-center[...,None,:])**2).sum(-2))
    js=inertia.reshape((len(u),)+(1,)*(prob.ndim-2)+(8,))
    mean=(prob*js).sum(-1,keepdims=True)
    ent=-(prob*np.log(prob+1.e-12)).sum(-1,keepdims=True)/np.float32(np.log(8))
    return np.concatenate([u[...,None]/.08,worlds[...,0,:]/SCALE,center/SCALE,dispersion/SCALE,
           (mean-.011)/.009,ent],-1).astype('f')
def assemble(u,rx,h,j,derivative,prev_cost=None,prev_info=None):
    cost=legacy.evidence(rx,h,prev_cost)
    weight=legacy.posterior(cost)
    prior=collapse(u,h,weight[:,:-1],j)
    post=collapse(u,h,weight[:,1:],j)
    info,q=information(rx-h[:,:,0,:3],derivative,prev_info)
    event=np.concatenate([rx/SCALE[:3],post[:,:,7:13],post[:,:,19:21],np.ones_like(u[...,None]),info.reshape(*u.shape,32)],2).astype('f')
    return prior,event,weight,cost[:,-1],q
def views(tag):
    src=d.read(tag,['commands','rx','plans'])
    b=world.load(tag)
    u=src['commands'][:,48:];rx=src['rx'][:,48:]
    h=b['h'][:,:,1:].transpose(0,2,1,3)
    return src,b,u,rx,h
def label(params):
    # Teacher only. The indicator signals an actual parameter switch, not mere motion, preload, or elapsed time.
    ticks=np.arange(48,160)
    after=ticks[None]>=params[:,16,None]
    change=np.stack([params[:,0]!=params[:,15],params[:,4]!=params[:,18],params[:,1]!=params[:,19]],1)
    return (after[:,:,None]&change[:,None]).astype('f')
def path(tag):return D/'pack'/(tag+'.npz')
def build(tag):
    f=path(tag)
    if f.with_suffix('.json').exists():load(tag);return
    src,b,u,rx,h=views(tag)
    rows=[]
    for i in range(0,len(u),256):
        sl=slice(i,i+256)
        x,o,mass,_,_=assemble(u[sl],rx[sl],h[sl],b['j'][sl],b['derivative'][sl])
        plan=collapse(src['plans'][sl],b['plan'][sl].transpose(0,2,3,4,1,5),
                  mass[:,OFFSETS,None,None],b['j'][sl])
        rows.append((x,o,plan))
    x,o,plan=[np.concatenate(z)for z in zip(*rows)]
    # All input features have been constructed before the loss arrays are opened.
    gold=d.read(tag,['params','truth','history'])
    values=dict(initial=b['context'],prior=x,event=o,plan=plan,
          target=gold['truth']/SCALE,one=gold['history'][:,48:]/SCALE,change=label(gold['params']))
    assert x.shape[1:]==(112,21) and o.shape[1:]==(112,44)and plan.shape[1:]==(3,8,10,21)
    assert all(a.dtype==np.float32 and np.isfinite(a).all()for a in values.values())
    np.testing.assert_array_equal(plan[:,:,1,:2],plan[:,:,3,:2])
    co.save(f,**values)
    co.write(f.with_suffix('.json'),dict(source=sign(),raw=co.sha(d.path(tag)),world=co.sha(world.path(tag)),
                    sha=co.sha(f),n=len(x),tag=tag))
    print('PACKED',tag,len(x),flush=True)
def load(tag,supervised=False):
    f=path(tag);r=json.loads(f.with_suffix('.json').read_text())
    assert r['source']==sign()and r['sha']==co.sha(f)and r['tag']==tag
    with np.load(f,allow_pickle=False)as a:
        keys=['initial','prior','event','plan']
        if supervised:keys+=['target','one','change']
        return tuple(a[k]for k in keys)
def pilot():
    src,b,u,rx,h=views('pilot')
    u,rx,h,j,S=(a[:64]for a in (u,rx,h,b['j'],b['derivative']))
    x,o,w,_,_=assemble(u,rx,h,j,S)
    alt=rx.copy();alt[:,42:]*=-3
    a,r,_,_,_=assemble(u,alt,h,j,S)
    np.testing.assert_array_equal(a[:,:43],x[:,:43])
    np.testing.assert_array_equal(r[:,:42],o[:,:42])
    first=assemble(u[:,:37],rx[:,:37],h[:,:37],j,S[:,:37])
    tail=assemble(u[:,37:],rx[:,37:],h[:,37:],j,S[:,37:],*first[-2:])
    for k,z in enumerate((x,o)):np.testing.assert_allclose(np.concatenate([first[k],tail[k]],1),z,rtol=2.e-6,atol=3.e-6)
    Z=np.zeros_like(S)
    assert not information(rx,Z)[0].any()
    # Identical sensor columns cannot be treated like independent directions.
    same=Z.copy();same[:,:,0,0]=1.;same[:,:,1,0]=1.
    both=information(rx,same)[0][:,-1,0,0]
    same[:,:,1,0]=0.;single=information(rx,same)[0][:,-1,0,0]
    assert np.all(single>both)
    co.write(D/'reports'/'projection.json',dict(code=sign(),n=len(u),zero_null=True,
        duplicate=float(both.mean()),isolated=float(single.mean()),same_prior=True))
def main():
    co.verify()
    with (D/'state'/'pack.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilot()
        with ProcessPoolExecutor(int(os.getenv('S_PACK','14')))as pool:list(pool.map(build,d.ORDER))
        co.write(D/'state'/'packed.json',dict(code=sign(),hashes={k:co.sha(path(k))for k in d.ORDER}))
if __name__=='__main__':main()
