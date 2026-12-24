"""Independent controller-development tasks, distinct from P2 and from policy training."""
from pathlib import Path
import time
import sys

import numpy as np
import torch as t

from base37 import D, SIGMA, UNIT, SCALE, sign, sha, get, load, save, write, digest_arrays
import draw37 as draw
import plant37 as plant
import bank37 as bank
import fit37

ROOT=D/'tasks'
TAGS={
    'pilot':(3700012,48,'id'),
    'control_valid':(3701082,256,'id'),
    'control_cal':(3701182,512,'id'),
    'brake':(3701650,256,'id'),
    'payload':(3701651,256,'challenge'),
    'reversal':(3701652,256,'restart'),
    'shock':(3701653,256,'future'),
    'track':(3701654,256,'id'),
}
TEST=('brake','payload','reversal','shock','track')
TOTAL=20
HORIZON=10


def target(tag,u):
    """Known task trajectory; type is randomly crossed on the validation and calibration roots."""
    seed,n,kind=TAGS[tag]
    gen=np.random.default_rng([seed,3742])
    x=np.arange(TOTAL+HORIZON)[None]
    phase=gen.choice([-1.,1.],(n,1))
    a=phase*gen.uniform(.028,.071,(n,1))
    ramp=a*np.clip((x+1)/4.,0.,1.)-1.5*a*np.clip((x-7)/5.,0.,1.)+.5*a*np.clip((x-15)/4.,0.,1.)
    if tag in ('brake','payload'):
        ramp*=0
    elif tag in ('control_cal','control_valid','pilot'):
        ramp[::2]=0.
    return draw.duplicate(ramp).astype('f')


def files(tag):
    return [ROOT/f'{tag}.{part}.npz' for part in ['observe','internal']]


def create(tag):
    seed,n,kind=TAGS[tag]
    f1,f2=files(tag)
    path=ROOT/f'{tag}.json'
    if path.exists():
        rec=get(path)
        assert rec['visible']==sha(f1) and rec['truth']==sha(f2)
        return
    prev=draw.SET[kind]
    draw.SET[kind]=(seed,n,160)
    try:
        z,u,eps,_,labels,gap,restart=draw.sample(kind)
    finally:
        draw.SET[kind]=prev
    x,past,_=plant.propagate(z,u)
    rx=plant.receive(past,eps)
    ref=target(tag,u)
    cal=fit37.calibration(u,rx)
    b=bank.observe(cal,u,rx)
    if tag=='shock':
        for value in [u,rx,ref,*b.values()]:
            np.testing.assert_array_equal(value[::2],value[1::2])
    rng=np.random.default_rng([seed,3743])
    noise=draw.duplicate(rng.normal(size=(n,TOTAL,3))*SIGMA)
    save(f1,cmd=u,packet=rx,ref=ref,**b,**{'fit_'+k:v for k,v in cal.items()})
    save(f2,z=z,x=x,labels=labels,noise=noise,past=past[...,3:6])
    write(path,dict(visible=sha(f1),truth=sha(f2),seed=seed,parents=n,source=sign(__file__,draw.__file__)))
    print(tag,seed,n,flush=True)


def public(tag):
    f=files(tag)[0]
    assert get(ROOT/f'{tag}.json')['visible']==sha(f)
    return load(f)


def distinct():
    keys=set()
    for k in TAGS:
        a=public(k)
        for u,r in zip(a['cmd'][::2],a['packet'][::2]):
            key=digest_arrays(u[:48],r[:48])
            assert key not in keys
            keys.add(key)
    for k in draw.SET:
        a=load(draw.basic_paths(k)[0],'commands','rx')
        for u,r in zip(a['commands'][::2],a['rx'][::2]):
            assert digest_arrays(u[:48],r[:48])not in keys
    cross=load(D/'cross'/'common.npz','commands','rx')
    for u,r in zip(cross['commands'][::2],cross['rx'][::2]):
        assert digest_arrays(u,r)not in keys
    write(ROOT/'distinct.json',dict(unique=len(keys),groups=TAGS))


class Object:
    """Only an issued command can obtain one new sensor packet."""
    def __init__(self,tag,index,sub=4):
        f=files(tag)[1]
        assert get(ROOT/f'{tag}.json')['truth']==sha(f)
        with np.load(f) as z:
            self.z=z['z'][index]
            self.x=z['x'][index].copy()
            self.noise=z['noise'][index]
            self.past=z['past'][index]
        self.index=0
        self.sub=sub

    def step(self,sent,previous):
        self.x,y,d=plant.propagate(self.z,sent[:,None],self.x,previous,
                                  160+self.index,self.sub,True)
        r=plant.receive(y[:,0],self.noise[:,self.index])
        self.index+=1
        return r,y[:,0],d[:,0]


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='verify':
        distinct()
    else:
        for tag in sys.argv[1:]:
            create(tag)
