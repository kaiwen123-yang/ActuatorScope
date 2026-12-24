"""At the same actuator state, is a fresh hypothesis useful before the next scheduled update?"""
from pathlib import Path
import sys
import time

import numpy as np
import torch as t

from base37 import D,SIGMA,SCALE,write,load,save,sign,sha,get,digest_arrays
import bank37 as bank
import plant37 as plant
import draw37 as draw
import laws37 as laws
import cadence37 as cad
import cross37 as cross

ROOT=D/'readout'
# 8 combinations use the same device, true switching fractions and noise at each restart.
AGES=(38,40,42,44)
OBS=(2,4,5,6)
EVENTS=('idle_load','idle_mix')
N=256
SEED=3701673
H=10
RATIOS=np.asarray([0.,-.04,.04,-.10,.10,-.18,.18,-.30,.30,-.45,.45,-.62,.62,-.82,.82,-1.,1.])
CELLS=[(kind,pos,k)for kind in EVENTS for pos in AGES for k in OBS]


def label(cell):
    return '_'.join(map(str,cell))


def design(cell):
    rng=np.random.default_rng([SEED,3780])
    z,u,noise,_=cross.inputs((cell[0],60,*cell[1:]),SEED,N)
    x,y,_=plant.propagate(z,u)
    packet=plant.receive(y,noise)
    goal=rng.uniform(.025,.069,N)*rng.choice([-1,1],N)
    goal[::2]=0.
    ref=draw.duplicate(goal)[:,None]*np.minimum(1.,(np.arange(H)[None]+1)/3.)
    first,_=laws.reference_action(laws.CONTINUE,packet[:,-1],ref[:,0],0.,u[:,-1])
    lo=np.maximum(-.15,u[:,-1]-laws.CONTINUE.slew)
    hi=np.minimum(.15,u[:,-1]+laws.CONTINUE.slew)
    a=first[:,None]+np.where(RATIOS<0,(first-lo)[:,None],(hi-first)[:,None])*RATIOS
    return z,x,u,packet,ref,a


def calibrate():
    z,x,u,r,ref,a=design(CELLS[0])
    cal=cross.fit37.calibration(u,r)
    f=ROOT/'initial.npz'
    save(f,u0=u[:,:48],r0=r[:,:48],**cal)
    signatures={digest_arrays(q[:48],v[:48])for q,v in zip(u[::2],r[::2])}
    assert len(signatures)==N
    def check(a,b):
        assert all(digest_arrays(q[:48],v[:48])not in signatures for q,v in zip(a[::2],b[::2]))
    for tag in draw.SET:
        v=load(draw.basic_paths(tag)[0],'commands','rx')
        check(v['commands'],v['rx'])
    for path in (D/'tasks').glob('*.observe.npz'):
        v=load(path,'cmd','packet')
        check(v['cmd'],v['packet'])
    c=load(cross.ROOT/'common.npz','commands','rx')
    check(c['commands'],c['rx'])
    write(ROOT/'initial.json',dict(sha=sha(f),parents=N,seed=SEED))


def held_out(cal,u,r,before):
    """Decide whether the incomplete correction better anticipated the most recent packet.
    No data after the preview time. The updated candidate is refitted only once at the full query.
    """
    length=before['seen'].shape[1]
    if length==1:
        return np.zeros(len(u),bool),np.zeros((len(u),2))
    trial=cad.partial(cal,u[:,:-1],r[:,:-1])
    a=bank.branch(trial,u[:,None,-1:])[:,0,0,1:].reshape(len(u),8,6)[:,:,:3]*SCALE[:3]
    b=before['seen'][:,-1,1:].reshape(len(u),8,6)[:,:,:3]*SCALE[:3]
    def error(q,p):
        innovation=(q-r[:,-1:, :])/np.array([.0015,.045,.035])
        return (np.log1p(.25*innovation**2).mean(-1)*p).sum(-1)
    new=error(a,trial['e'][:,:,16])
    old=error(b,before['evidence'][:,-1,:,16])
    return new<old,np.column_stack([old,new])


def generate(cell):
    key=label(cell)
    initial=ROOT/'initial.npz'
    assert sha(initial)==get(ROOT/'initial.json')['sha']
    cal=load(initial)
    z,x,u,r,ref,actions=design(cell)
    np.testing.assert_array_equal(cal.pop('u0'),u[:,:48])
    np.testing.assert_array_equal(cal.pop('r0'),r[:,:48])
    n,L=u.shape
    dummy=np.zeros((n,1,1))
    b=cad.features(cal,u,r,dummy)
    del b['before'],b['after']
    normal=bank.observe(cal,u,r)
    query=cad.partial(cal,u,r)
    b['complete']=np.full(n,int((L-48)%8==0))
    b['gate'],b['error']=held_out(cal,u,r,b)
    b['ref']=ref
    b['first']=actions
    b['packet']=r[:,-1]
    b['delay']=normal['delay']
    for k in ('xs','ms'):
        b['old_'+k]=normal[k]
        b['new_'+k]=query[k]
    f=ROOT/'visible'/(key+'.npz')
    internal=ROOT/'internal'/(key+'.npz')
    save(f,**b)
    save(internal,x=x,z=z,previous=u[:,-1],offset=np.array(L))
    write(ROOT/'visible'/(key+'.json'),dict(sha=sha(f),hidden=sha(internal),parents=N,
               cell=cell,tail=b['seen'].shape[1],source=sign(__file__,cad.__file__)))
    print('prepared',cell,L,b['seen'].shape[1],flush=True)


def truth(cell):
    key=label(cell)
    rec=get(ROOT/'visible'/(key+'.json'))
    path=ROOT/'internal'/(key+'.npz')
    assert sha(path)==rec['hidden']
    obs=load(ROOT/'visible'/(key+'.npz'),'ref','first')
    src=load(path)
    n,j=obs['first'].shape
    tile=lambda x:np.repeat(x,j,axis=0)
    command=obs['first'].reshape(-1)
    prev=tile(src['previous'])
    params=tile(src['z'])
    state=tile(src['x'])
    reference=tile(obs['ref'])
    rng=np.random.default_rng([SEED,3781])
    noise=tile(draw.duplicate(rng.normal(size=(N,H,3))*SIGMA))
    samples=[];dense=[]
    for i in range(H):
        if i:
            command,_=laws.reference_action(laws.CONTINUE,packet,reference[:,i],0.,prev)
        state,y,d=plant.propagate(params,command[:,None],state,prev,int(src['offset'])+i,4,True)
        packet=plant.receive(y[:,0],noise[:,i])
        samples.append(y[:,0,3:6])
        dense.append(d[:,0])
        prev=command
    from base37 import metrics,delta
    w=np.stack(samples,1).reshape(n,j,H,3)
    point=metrics(w,obs['ref'][:,None])
    hi=np.stack(dense,1).reshape(n,j,H,6)
    fine=np.stack([hi[...,0].max(-1),np.sqrt(hi[...,1].mean(-1)),
                   hi[...,2].max(-1),np.sqrt(hi[...,3].mean(-1))],-1)
    f=ROOT/'actual'/(key+'.npz')
    save(f,point=delta(point),fine=fine-fine[:,:1],q=w[...,0])
    print('actual',cell,flush=True)
    return sha(f)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='init':
        calibrate()
    elif sys.argv[1]=='actual':
        idx=int(sys.argv[2])
        rec={label(k):truth(k)for k in CELLS[idx::4]}
        write(ROOT/'actual'/f'part{idx}.json',rec)
    else:
        for i in CELLS[int(sys.argv[1])::4]:
            generate(i)
