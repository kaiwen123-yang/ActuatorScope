"""A. Inertia alternatives, pre-assimilation evidence and history-only branch priors."""
import numpy as np
from scipy.signal import lfilter
import sys,json,fcntl,os
from concurrent.futures import ProcessPoolExecutor
import p1r_world as world
from p1r_data import co,D,SCALE,CUTS,START,ORDER,load as read
W=8
PRIOR=np.array([.55,*([.45/7]*7)],dtype='f')
SENSOR=np.array([.002,.06,.05],dtype='f')
OFFSETS=tuple(k-START for k in CUTS)
def signature():return [co.sha(__file__),*world.sign()]
def posterior(cost):
    logits=np.log(PRIOR)-1.6*cost
    m=np.exp(logits-logits.max(-1,keepdims=True))
    return (m/m.sum(-1,keepdims=True)).astype('f')
def evidence(rx,worlds,init=None,mask=None):
    # worlds: rows x frames x hypotheses x six observables/physical predictions.
    if init is None:init=np.zeros((len(rx),W),'f')
    e=(rx[:,:,None,:]-worlds[...,:3])/SENSOR
    if mask is not None:e=e*mask[:,:,None,None]
    score=np.log1p(.25*e**2).mean(-1)
    # First clip one sensor outlier through the robust cost, then discount evidence.
    out,_=lfilter([1.],[1.,-.86],score,axis=1,zi=(.86*init)[:,None])
    return np.concatenate([init[:,None],out.astype('f')],1)
def features(u,worlds,weights,inertia):
    weights=np.broadcast_to(weights,(*u.shape,8))
    ref=(weights[...,None]*worlds).sum(-2)
    var=(weights[...,None]*(worlds-ref[...,None,:])**2).sum(-2)
    js=inertia.reshape((len(u),)+(1,)*(weights.ndim-2)+(8,))
    avg=(weights*js).sum(-1,keepdims=True)
    entropy=-(weights*np.log(weights+1.e-12)).sum(-1,keepdims=True)/np.float32(np.log(8))
    return np.concatenate([u[...,None]/.08,ref/SCALE,np.sqrt(var)/SCALE,(avg-.011)/.009,entropy],-1).astype('f')
def log_tape(u,rx,h,j,cost,adaptive=True,mask=None):
    if mask is None:mask=np.ones_like(u)
    if adaptive:
        mass=posterior(cost)
        if np.any(mask==0):
            for t in range(len(u[0])):
                mass[:,t+1]=np.where(mask[:,t,None]>0,mass[:,t+1],mass[:,t])
    else:
        mass=np.zeros_like(cost);mass[:,:,0]=1
    ref=features(u,h,mass[:,:-1],j)
    updated=(mass[:,1:,:,None]*h).sum(-2)/SCALE
    after=np.concatenate([rx/SCALE[:3]*mask[...,None],updated,mask[...,None]],-1)
    return ref,after.astype('f'),mass
def view(tag):
    # Never read teacher channels or group attributes.
    obs=read(tag,['commands','rx','plans'])
    b=world.load(tag)
    u=obs['commands'][:,START:];rx=obs['rx'][:,START:]
    h=b['h'][:,:,1:].transpose(0,2,1,3)
    return obs,b,u,rx,h,evidence(rx,h)
def assemble(tag,adaptive=True):
    obs,b,u,rx,h,cost=view(tag)
    inp,update,mass=log_tape(u,rx,h,b['j'],cost,adaptive)
    prior=mass[:,OFFSETS]
    plans=features(obs['plans'],b['plan'].transpose(0,2,3,4,1,5),prior[:,:,None,None],b['j'])
    assert prior.shape==(len(u),3,8)
    np.testing.assert_array_equal(plans[:,:,1,:2],plans[:,:,3,:2])
    return b['context'],inp,update,plans
def path(tag,adaptive=True):return D/'pack'/(tag+('_active'if adaptive else '_fixed')+'.npz')
def get(tag,adaptive=True,labels=True):
    f=path(tag,adaptive)
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['source']==signature()and meta['hash']==co.sha(f)and meta['active']==adaptive and meta['tag']==tag
    with np.load(f,allow_pickle=False)as q:
        return tuple(q[k] for k in (('context','input','update','plans','target','one')if labels else ('context','input','update','plans')))
def build(tag):
    for adaptive in (True,False):
        f=path(tag,adaptive)
        if f.with_suffix('.json').exists():get(tag,adaptive);continue
        c,x,a,v=assemble(tag,adaptive)
        y=read(tag,['truth','history'])
        z=dict(context=c,input=x,update=a,plans=v,target=y['truth']/SCALE,one=y['history'][:,START:]/SCALE)
        assert c.shape[1:]==(10,)and x.shape[1:]==(112,15)and a.shape[1:]==(112,10)
        assert all(r.dtype==np.float32 and np.isfinite(r).all()for r in z.values())
        co.save(f,**z)
        co.write(f.with_suffix('.json'),dict(source=signature(),hash=co.sha(f),tag=tag,active=adaptive,world=co.sha(world.path(tag))))
    print('PACK',tag,flush=True)
def pilot():
    obs,b,u,rx,h,cost=view('pilot')
    ref,after,w=log_tape(u,rx,h,b['j'],cost)
    alt=rx.copy();alt[:,39:]*=-3
    x,z,q=log_tape(u,alt,h,b['j'],evidence(alt,h))
    np.testing.assert_array_equal(ref[:,:40],x[:,:40])
    np.testing.assert_array_equal(after[:,:39],z[:,:39])
    np.testing.assert_array_equal(w[:,:40],q[:,:40])
    # Split execution must preserve the accumulated prior including the initial lag.
    second=evidence(rx[:,39:],h[:,39:],cost[:,39])
    np.testing.assert_allclose(second,cost[:,39:],rtol=3e-6,atol=1e-6)
def main():
    co.verify()
    with (D/'state'/'pack.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilot()
        with ProcessPoolExecutor(6)as pool:list(pool.map(build,ORDER))
        co.write(D/'state'/'packed.json',dict(source=signature(),files={path(tag,k).name:co.sha(path(tag,k))for tag in ORDER for k in (False,True)}))
if __name__=='__main__':main()
