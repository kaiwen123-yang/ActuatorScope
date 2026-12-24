"""Within-device timing intervention: cross preload placement, hold duration and packets."""
from pathlib import Path
import sys
import time

import numpy as np
import torch as t

from base37 import D,RUN,TOP,sign,sha,get,write,load,save,SIGMA,UNIT,rms,pair,digest_arrays
import draw37 as draw
import plant37 as sim
import bank37 as bank
import fit37

ROOT=D/'cross'
SEED=3701262
N=512
POSITIONS=(1,8,40,76)
GAPS=(0,2,5,12,24,48,60,92,99,150)
RECEIVED=(0,1,2,5,8,16)
TYPES=('idle_load','dry','gear','idle_mix')
GRID=[('preload',gap,pos,5) for pos in POSITIONS for gap in GAPS]
GRID.extend(('preload',92,40,k) for k in RECEIVED if k!=5)
GRID.extend((kind,60,40,k) for kind in TYPES for k in RECEIVED)


def name(row):
    return '_'.join(map(str,row))


def inputs(spec,seed=SEED,n=N):
    kind,gap,pos,restart=spec
    rng=np.random.default_rng([seed,3717])
    hard=rng.random(n)<.35
    pars,base=draw.devices(seed,n,310,hard,np.zeros(n,bool))
    z=draw.duplicate(pars)
    sign0=rng.choice([-1.,1.],n)
    pulse=draw.duplicate(rng.uniform(.052,.11,n)*sign0)
    if kind=='preload':
        pulse[1::2]*=-1.
    amp=draw.duplicate(rng.uniform(.02,.102,n)*sign0)
    stop=48+pos+7
    L=stop+gap+restart
    cmd=draw.duplicate(base[:,:L])
    cmd[:,stop-7:stop]=pulse[:,None]
    cmd[:,stop:stop+gap]=0.
    if restart:
        cmd[:,-restart:]=amp[:,None]*np.minimum(1.,np.arange(1,restart+1)/5.)
    change=stop+rng.integers(0,max(1,gap),n)
    draw.intervene(z,np.full(n,kind),change,rng)
    # Noise has a shared origin and an event-locked release segment for comparisons.
    rng=np.random.default_rng([seed,3718])
    noise=rng.normal(size=(n,310,3))*SIGMA
    release=rng.normal(size=(n,16,3))*SIGMA
    if restart:
        noise[:,L-restart:L]=release[:,:restart]
    return z,cmd,draw.duplicate(noise[:,:L]),draw.library(seed,n)


def simulate(spec,seed=SEED,n=N):
    z,u,eps,plans=inputs(spec,seed,n)
    end,y,_=sim.propagate(z,u)
    observed=sim.receive(y,eps)
    target,_=sim.forks(z,end,u[:,-1],u.shape[1],plans)
    return u,observed,plans,target[...,:6].astype('f')


def calibration():
    # Every cell has the same 48-packet calibration. Cross-check primary population separation.
    u,r,_,_=simulate(GRID[0])
    known={digest_arrays(a[:48],b[:48])for a,b in zip(u[::2],r[::2])}
    assert len(known)==N
    for tag in draw.SET:
        p=load(draw.basic_paths(tag)[0],'commands','rx')
        assert all(digest_arrays(a[:48],b[:48])not in known for a,b in zip(p['commands'][::2],p['rx'][::2]))
    c=fit37.calibration(u,r)
    f=ROOT/'common.npz'
    save(f,commands=u[:,:48],rx=r[:,:48],**c)
    write(ROOT/'common.json',dict(initial=sha(f),seed=SEED,unique=N,distinct_from_primary=True))


def draw_block(idx,total):
    f=ROOT/'common.npz'
    assert get(ROOT/'common.json')['initial']==sha(f)
    cal=load(f)
    u0=cal.pop('commands')
    r0=cal.pop('rx')
    rows=[]
    for spec in GRID[idx::total]:
        tag=name(spec)
        visible=ROOT/(tag+'.bank.npz')
        labels=ROOT/(tag+'.target.npz')
        stamp=ROOT/(tag+'.json')
        if stamp.is_file():
            rec=get(stamp)
            assert rec['bank']==sha(visible) and rec['target']==sha(labels)
            rows.append(rec)
            continue
        u,r,p,y=simulate(spec)
        np.testing.assert_array_equal(u0,u[:,:48])
        np.testing.assert_array_equal(r0,r[:,:48])
        q=bank.observe(cal,u,r)
        q['plans']=bank.branch(q,p)
        save(visible,**q)
        save(labels,truth=y)
        eq=(r[::2]==r[1::2]).all(-1)
        unseen=eq.all(-1)
        if unseen.any() and spec[0]!='preload':
            for x in q.values():
                np.testing.assert_array_equal(x[::2][unseen],x[1::2][unseen])
        # These counts describe shared simulation noise, never live change detectors.
        rec=dict(tag=tag,spec=spec,parents=N,exact_same_packets=int(unseen.sum()),
                 same_commands=int((u[::2]==u[1::2]).all(1).sum()),frames=u.shape[1],
                 bank=sha(visible),target=sha(labels),code=sign(__file__))
        write(stamp,rec)
        rows.append(rec)
        print('cross',tag,rec['exact_same_packets'],flush=True)
    write(ROOT/f'block{idx}.json',rows)


def check():
    # With common device, intervention and history all shorter restart windows
    # must match exactly. At different gap lengths all pre-release histories match.
    groups=0
    for label,gap in [('preload',92),*[(x,60) for x in TYPES]]:
        full=simulate((label,gap,40,16),SEED,16)
        for k in RECEIVED:
            a=simulate((label,gap,40,k),SEED,16)
            for i in [0,1]:
                np.testing.assert_array_equal(a[i],full[i][:,:a[i].shape[1]])
            np.testing.assert_array_equal(a[2],full[2])
            groups+=1
    for pos in POSITIONS:
        full=simulate(('preload',150,pos,5),SEED,16)
        for gap in GAPS:
            a=simulate(('preload',gap,pos,5),SEED,16)
            for i in [0,1]:
                np.testing.assert_array_equal(a[i][:,:-5],full[i][:,:a[i].shape[1]-5])
            groups+=1
    assert len(GRID)==len(set(GRID))
    write(ROOT/'audit.json',dict(checked_groups=groups,parents=16,grid=len(GRID)))


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='calibrate':
        calibration()
    elif sys.argv[1]=='check':
        check()
    else:
        draw_block(int(sys.argv[1]),int(sys.argv[2]))
