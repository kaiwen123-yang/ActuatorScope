"""C15: per-frame transmission and current labels for fixed B4 posterior development.
No future label is a model input. Existing B4 simulator and noise draws are replayed exactly.
"""
import sys
import numpy as np
import torch as t
from base37 import D,SIGMA,SEEDS,sha,get,load,sign,digest_arrays,save,write
import draw37 as draw
import plant37 as sim
import laws37 as law
import fit37
import bank37 as bank
import query_data37 as q
from query_fit37 import FIT

ROOT=D/'burden'
TRAIN=tuple(q.TRAIN)
DEV=('demo','validation',*TRAIN)
DATA={
    'release':(3701720,256,'id'),
    'loaded':(3701721,256,'challenge'),
    'rotating':(3701722,256,'restart'),
    'shift':(3701723,256,'future')}
TEST=tuple(DATA)
HELD=(law.Law('R1',.25,.006,.45,.003,.054),law.Law('R2',.16,.012,1.05,.006,.041))
HOLD=30


def public(tag):
    f=ROOT/'observed'/f'{tag}.npz'
    assert get(f.with_suffix('.json'))['visible']==sha(f)
    return load(f)


def hidden(tag):
    f=ROOT/'objects'/f'{tag}.npz'
    assert get(ROOT/'observed'/f'{tag}.json')['hidden']==sha(f)
    return load(f)


def calculate(tag):
    seed,parents,family=DATA[tag]
    old=draw.SET[family]
    draw.SET[family]=(seed,parents,160)
    try:
        z,u,noise,_,kind,_,_=draw.sample(family)
    finally:
        draw.SET[family]=old
    rng=np.random.default_rng([seed,37157])
    if tag=='shift':
        z[1::2,16]=160+rng.integers(0,8,parents)
    x,past,_=sim.propagate(z,u)
    packet=sim.receive(past,noise)
    amp=rng.uniform(.025,.082,(parents,1))*rng.choice([-1.,1.],(parents,1))
    j=np.arange(HOLD)[None]
    ramp=np.clip((j+1)/4.,0,1)-1.6*np.clip((j-7)/5.,0.,1.)+.6*np.clip((j-15)/5.,0.,1.)
    swing=np.sin((j+1)*rng.uniform(.21,.49,(parents,1)))*np.clip((24.-j)/4.,0,1)
    goal=np.where(np.arange(parents)[:,None]%2,swing,ramp)*amp
    if tag=='release':
        goal*=0.
    ref=draw.duplicate(goal)
    eps=draw.duplicate(rng.normal(size=(parents,HOLD,3))*SIGMA)
    if tag=='shift':
        for v in (u,packet,ref,eps):
            np.testing.assert_array_equal(v[::2],v[1::2])
    a,_=law.reference_action(law.CONTINUE,packet[:,-1],ref[:,0],0.,u[:,-1])
    lo=np.maximum(-.15,u[:,-1]-.047)
    hi=np.minimum(.15,u[:,-1]+.047)
    r=q.first.RATIOS
    first=a[:,None]+np.where(r<0,(a-lo)[:,None],(hi-a)[:,None])*r
    f=ROOT/'observed'/f'{tag}.npz'
    o=ROOT/'objects'/f.name
    save(f,cmd=u,packet=packet,ref=ref,first=first)
    save(o,z=z,x=x,noise=eps,past=past[...,3:6],kind=kind)
    write(f.with_suffix('.json'),dict(visible=sha(f),hidden=sha(o),source=sign(__file__,draw.__file__,sim.__file__),spec=DATA[tag]))


def distinct():
    keys=set()
    def add(u,r):
        for x,y in zip(u[::2],r[::2]):
            f=digest_arrays(x[:48].astype('d'),y[:48].astype('d'))
            assert f not in keys
            keys.add(f)
    for tag in draw.SET:
        z=load(draw.basic_paths(tag)[0],'commands','rx')
        add(z['commands'],z['rx'])
    for p in [*(D/'tasks').glob('*.observe.npz'),*(D/'moments/fresh').glob('*_public.npz')]:
        z=load(p,'cmd','packet')
        add(z['cmd'],z['packet'])
    for p in (D/'query/primary').glob('*.npz'):
        z=load(p,'u','r')
        add(z['u'],z['r'])
    for p,i,j in [(D/'cross/common.npz','commands','rx'),(D/'readout/initial.npz','u0','r0')]:
        z=load(p,i,j)
        add(z[i],z[j])
    before=len(keys)
    assert before==get(D/'moments/fresh/distinct.json')['total']
    for tag in TEST:
        z=public(tag)
        add(z['cmd'],z['packet'])
    write(ROOT/'distinct.json',dict(prior=before,total=len(keys),groups=DATA,laws=[list(x)for x in HELD],
          public={tag:get(ROOT/'observed'/f'{tag}.json')for tag in TEST}))


def estimate(tag):
    v=public(tag)
    cal=fit37.calibration(v['cmd'],v['packet'])
    b=bank.observe(cal,v['cmd'],v['packet'])
    f=ROOT/'bank'/f'{tag}.npz'
    save(f,**b,**{'fit_'+k:x for k,x in cal.items()})
    write(f.with_suffix('.json'),dict(visible=sha(ROOT/'observed'/f.name),sha=sha(f),source=sign(__file__,bank.__file__)))


def observed(tag):
    f=ROOT/'bank'/f'{tag}.npz'
    r=get(f.with_suffix('.json'))
    assert r['visible']==sha(ROOT/'observed'/f.name)and r['sha']==sha(f)
    return {**public(tag),**load(f)}


def branches(z,x,u,packet,target,noise,first=None):
    n=len(u)
    k=len(HELD)if first is None else first.shape[1]
    tile=lambda v:np.repeat(v,k,0)
    state,params,previous,sensor=tile(x),tile(z),tile(u[:,-1]),tile(packet[:,-1])
    integral=np.zeros(n*k)
    seq=[];high=[];series=[]
    for j in range(HOLD if first is None else 10):
        if first is None:
            cmd=np.empty_like(previous)
            for i,r in enumerate(HELD):
                cmd[i::k],integral[i::k]=law.reference_action(r,sensor[i::k],target[:,j],
                                    integral[i::k],previous[i::k])
        elif j==0:
            cmd=first.reshape(-1)
        else:
            cmd,_=law.reference_action(law.CONTINUE,sensor,tile(target[:,j]),0.,previous)
        state,wave,d=sim.propagate(params,cmd[:,None],state,previous,u.shape[1]+j,4,True)
        previous=cmd
        sensor=sim.receive(wave[:,0],tile(noise[:,j]))
        seq.append(np.column_stack((cmd,wave[:,0,:6])))
        high.append(d[:,0,:4])
        series.append(np.column_stack((wave[:,0,5],wave[:,0,4],d[:,0,0],
                                       np.sqrt(d[:,0,1]),d[:,0,2],np.sqrt(d[:,0,3]))))
    seq=np.stack(seq,1).reshape(n,k,-1,7)
    high=np.stack(high,1).reshape(n,k,-1,4)
    all_frames=np.stack(series,1).reshape(n,k,-1,6)
    measure=np.stack([high[...,0].max(-1),np.sqrt(high[...,1].mean(-1)),
                     high[...,2].max(-1),np.sqrt(high[...,3].mean(-1))],-1)
    assert (all_frames[...,2]>=abs(all_frames[...,0])-1.e-10).all()
    assert (all_frames[...,4]>=abs(all_frames[...,1])-1.e-10).all()
    return seq,measure,all_frames


def truth(tag):
    f=ROOT/'teacher'/f'{tag}.npz'
    if tag in DEV:
        v=q.primary(tag)
        h=q.Q/'hidden'/f.name
        assert sha(h)==get(q.Q/'primary'/f'{tag}.json')['hidden']
        z=load(h)
        rng=np.random.default_rng([q.FLOW[tag][0],3787])
        stream=draw.duplicate(rng.normal(size=(len(z['x'])//2,30,3))*SIGMA)
        chosen=list(FIT)
        seq,dense,labels=branches(z['z'],z['x'],v['u'],v['r'],v['ref'],stream,v['options'][:,chosen])
        old=q.Q/'teachers'/f.name
        assert sha(old)==get(old.with_suffix('.json'))['sha']
        gold=load(old,'dev','dense')
        np.testing.assert_array_equal(seq.astype('f'),gold['dev'][:,chosen])
        np.testing.assert_array_equal(dense,gold['dense'][:,chosen])
        save(f,labels=labels.astype('f'))
        source=sha(old)
    else:
        v=public(tag)
        z=hidden(tag)
        inputs=(z['z'],z['x'],v['cmd'],v['packet'],v['ref'],z['noise'])
        seq,dense,labels=branches(*inputs,v['first'])
        feedback,extra,refined=branches(*inputs)
        save(f,labels=labels,dev=seq,dense=dense,held=feedback,held_frames=refined,held_dense=extra)
        source=sha(ROOT/'objects'/f.name)
    write(f.with_suffix('.json'),dict(rows=len(labels),source=sign(__file__,sim.__file__),input=source,sha=sha(f)))
    print(tag,len(labels),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='distinct':
        distinct()
    else:
        for tag in sys.argv[2:]:
            {'bank':estimate,'generate':calculate,'truth':truth}[sys.argv[1]](tag)
