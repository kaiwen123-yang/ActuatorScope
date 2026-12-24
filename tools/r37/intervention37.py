"""Controlled paired labels with a common dev law; none of the four held-out laws are used."""
import sys
import numpy as np
from base37 import D, SIGMA, UNIT, SCALE, get, load, save, sha, sign, write
import draw37 as data
import laws37 as law
import plant37 as plant

PATH=D/'interventions'
H=16
ACTIONS=8
TRAIN=data.TRAIN[:24]
SPLITS=(*TRAIN,'pilot','valid')


def targets(tag):
    seed,n,_=data.SET[tag]
    rng=np.random.default_rng([seed,3728])
    rand=lambda a,b:rng.uniform(a,b,(n,1))
    j=np.arange(H)[None]
    phase=rng.choice([-1,1],(n,1))
    move=phase*rand(.016,.079)*np.clip((j+1)/rand(1.,5.),0.,1.)
    second=phase*rand(.022,.122)*np.clip((j-rand(5.,10.))/rand(2.,5.),0.,1.)
    goal=(move-second)*(rand(0.,1.)>.28)
    sign=rng.choice([-1.,1.],(n,1))
    a=sign*rand(.016,.04)
    # First five actions differ only in the immediate attempted command. Delays,
    # a biphasic pulse, and a smooth offset fill out the support for feedback.
    offset=np.stack([a*j*0.,a*(j==0),-a*(j==0),.25*a*(j==0),-.25*a*(j==0),
                     .44*a*(j==1),a*((j==0)-.49*(j==1)),
                     .75*a*np.exp(-j/2.6)],1)
    return data.duplicate(goal).astype('f'),data.duplicate(offset).astype('f')


def simulate(tag,noise_scale=1.):
    assert tag in SPLITS
    seed,n,L=data.SET[tag]
    vis,teacher=data.basic_paths(tag)
    old=get(D/'meta'/f'{tag}.raw.json')
    assert sha(vis)==old['visible']and sha(teacher)==old['teacher']
    samples=load(vis,'commands','rx')
    hidden=load(teacher,'end','param')
    ref,edit=targets(tag)
    rng=np.random.default_rng([seed,3729])
    noise=data.duplicate(rng.normal(size=(n,H,3))*SIGMA*noise_scale)
    # Each member sees its own simulated sensor sequence, with the same noise draws
    # across policy interventions and response twins. No target is passed to the learner.
    p=2*ACTIONS
    copies=lambda arr:np.repeat(arr,p,axis=0)
    params=copies(hidden['param'])
    x=copies(hidden['end'])
    previous=copies(samples['commands'][:,-1])
    sensor=copies(samples['rx'][:,-1])
    integral=np.zeros_like(previous)
    known=copies(ref)
    offsets=np.tile(edit[:,None],(1,2,1,1)).reshape(-1,H).astype('d')
    feedback=np.tile(np.arange(p)>=ACTIONS,2*n)
    errors=copies(noise)
    records=[]
    for k in range(H):
        request=known[:,k].astype('d')
        u,_=law.reference_action(law.CONTINUE,sensor,request,integral,previous,offsets[:,k])
        if k>0:
            open_u=np.clip(request+offsets[:,k],previous-law.CONTINUE.slew,previous+law.CONTINUE.slew)
            u=np.where(feedback,u,open_u.clip(-.15,.15))
        x,y,_=plant.propagate(params,u[:,None],x,previous,L+k)
        previous=u
        sensor=plant.receive(y[:,0],errors[:,k])
        records.append(np.column_stack([u,y[:,0,:6]]))
    result=np.stack(records,1).reshape(2*n,2,ACTIONS,H,7)
    np.testing.assert_array_equal(result[:,0,:,0],result[:,1,:,0])
    np.testing.assert_array_equal(result[:,:,0,0],result[:,:,5,0])
    assert np.isfinite(result).all()
    return result.astype('f')


def path(tag):
    return PATH/f'{tag}.npz'


def one(tag):
    f=path(tag)
    meta=f.with_suffix('.json')
    sig=sign(__file__,law.__file__,plant.__file__)
    if meta.is_file():
        rec=get(meta)
        assert rec['source']==sig and rec['sha']==sha(f)
        return
    y=simulate(tag)
    scale=np.r_[np.float32(.08),SCALE]
    save(f,observations=y/scale)
    write(meta,dict(sha=sha(f),source=sig,parents=len(y)//2,compare=float(np.abs(
        y[:,0,:,1:,0]-y[:,1,:,1:,0]).mean()),branches=len(y)*2*ACTIONS))
    print(tag,len(y),time_stamp(),flush=True)


def time_stamp():
    import time
    return time.strftime('%T')


if __name__=='__main__':
    for k in sys.argv[1:]:
        one(k)
