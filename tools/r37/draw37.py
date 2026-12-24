"""Synthetic paired R37 design. Hides all plant parameters and outcomes from inference."""
import sys
import time
from pathlib import Path
import numpy as np

import plant37 as sim
from base37 import D, LEGACY, SIGMA, UNIT, get, write, save, load, sha, sign, digest_arrays
import p1m

NAMES = ('preload','load','dry','gear','mix','idle_load','idle_mix','clock','stationary','future')
TRAIN = [f'train{i:02d}' for i in range(48)]
P1 = ['id','heavy','idle','post','long','truechange','matched']
P2 = ['feedback','challenge','restart','future']
OTHER = ['acquire','acquire_hard','acquire_delay','acquire_future']
SET = {'pilot':(3700001,128,160), 'valid':(3701001,1024,160), 'cal':(3701101,1024,160),
       **{k:(3700100+i,1024,160 if i%3!=2 else 224) for i,k in enumerate(TRAIN)},
       **{k:(3701200+i,1024,224 if k=='long' else 160) for i,k in enumerate(P1)},
       **{k:(3701400+i,512,160) for i,k in enumerate(P2)},
       **{k:(3701600+i,512,160) for i,k in enumerate(OTHER)}}


def duplicate(a):
    return np.repeat(a,2,0)


def excitation(seed,count,length):
    rng = np.random.default_rng([seed,3701])
    uniform = lambda a,b:rng.uniform(a,b,count)
    # Use the original calibration family. Switches below are sampled only after calibration.
    p1m.TAGS['r37'] = seed,count,0
    z,init = p1m.sample('r37')[:2]
    z[:,16]=5000
    z[:,15]=z[:,0]
    t = np.arange(length)[None,:]
    cmd = uniform(.02,.085)[:,None]*np.sin(t*uniform(.23,1.15)[:,None]+uniform(-1,1)[:,None])
    cmd += uniform(.02,.087)[:,None]*np.sin(.29*t+uniform(-.7,.7)[:,None])
    cmd[:,:48]=init
    return z,cmd


def devices(seed,count,length,hard,match):
    rng = np.random.default_rng([seed,3702])
    U = lambda a,b:rng.uniform(a,b,count)
    z,u = excitation(seed,count,length)
    if np.any(hard):
        high=z.copy()
        high[:,0]=U(.012,.0195)
        high[:,2]=U(.004,.010)
        high[:,6]=rng.integers(8,19,count)
        high[:,7]=rng.integers(1,7,count)
        high[:,8]=U(.35,.81)
        high[:,9]=rng.choice([-1.,1.],count)*U(.14,.36)
        high[:,10]=U(.2,.77)
        high[:,11]=U(.42,.93)
        high[:,12]=U(.44,1.22)
        high[:,13]=U(72,110)
        high[:,14]=U(1.64,2.23)
        high[:,17]=U(.005,.022)
        z[hard]=high[hard]
    z[match,9:13]=0.
    z[match,17]=0.
    z[match,13:15]=[120.,2.6]
    z[:,15]=z[:,0]
    return np.column_stack([z,z[:,[4,1,2,5,6]]]),u


def intervene(z,labels,event,rng):
    p=z[1::2]
    U=lambda lo,hi:rng.uniform(lo,hi,len(labels))
    group=lambda *args:np.isin(labels,args)
    mix=group('mix','idle_mix','future')
    load_change=group('load','idle_load')|mix
    friction=group('dry')|mix
    gear=group('gear')|mix
    clock=group('clock')|mix
    p[:,16]=np.where(load_change|friction|gear|clock,event,5000)
    p[:,15]=np.where(load_change,np.where(p[:,0]>.011,U(.0038,.008),U(.015,.0195)),p[:,0])
    factor=np.where(U(0,1)<.5,U(.32,.67),U(1.45,2.15))
    p[:,18]=np.where(friction,np.clip(p[:,4]*factor,.012,.29),p[:,4])
    p[:,21]=np.where(friction,np.clip(p[:,5]/factor,.025,7.),p[:,5])
    ratio=np.where(U(0,1)<.5,U(.55,.78),U(1.25,1.62))
    p[:,19]=np.where(gear,np.clip(p[:,1]*ratio,28.,202.),p[:,1])
    p[:,20]=np.where(gear,np.clip(p[:,2]/ratio,.0003,.011),p[:,2])
    p[:,22]=np.where(clock,p[:,6]+np.where(p[:,6]<=9,1.,-1.)*rng.integers(2,7,len(p)),p[:,6])


def library(seed,n,h=10):
    """Arms receive identical known controls. No hidden-device fields in the design."""
    rng=np.random.default_rng([seed,3703])
    U=lambda a,b:rng.uniform(a,b,(n,1))
    t=np.arange(h)[None]
    amp=U(.017,.087)*rng.choice([-1.,1.],(n,1))
    pulse=amp*np.exp(-t/U(2.1,4.5))
    hold=U(-.074,.074)
    move=U(-.11,.11)*np.sin(t*U(.16,.8)+U(-3.14,3.14))
    knots=rng.uniform(-.11,.11,(n,4))
    ramp=np.stack([np.interp(t[0],np.linspace(0,h-1,4),v)for v in knots])
    out=np.stack([0*pulse,pulse,pulse*U(1.3,1.95),pulse-.83*amp*((t>=2)&(t<5)),
                  hold*np.exp(-.58*t),-amp*.44*(t>=1)*np.exp(-.58*np.maximum(0,t-1)),move,ramp],1)
    return duplicate(out)


def sample(tag):
    seed,n,L=SET[tag]
    rng=np.random.default_rng([seed,3704])
    U=lambda a,b:rng.uniform(a,b,n)
    names=np.array(NAMES)[rng.permutation(n)%9]
    forced={'idle':'preload','post':'preload','long':'preload','truechange':'idle_load',
            'restart':'idle_mix','future':'future','matched':'stationary',
            'acquire':'idle_load','acquire_hard':'idle_mix','acquire_delay':'clock',
            'acquire_future':'future'}
    if tag in forced:
        names[:]=forced[tag]
    hard=U(0,1)<.35
    if tag in ('heavy','challenge','acquire_hard'):hard[:]=True
    if tag in ('matched','acquire'):hard[:]=False
    z,u=devices(seed,n,L,hard,np.full(n,tag=='matched'))
    z=duplicate(z)
    u=duplicate(u)
    idle=np.isin(names,['preload','idle_load','idle_mix'])
    restart=rng.choice([0,1,2,5,8,16],n)
    gap=rng.integers(4,82 if L==160 else 146,n)
    if tag in ('idle','post','long','restart','truechange'):
        gap[:]=150 if tag=='long' else 92 if tag in ('idle','post') else 60
        restart[:]=0 if tag=='idle' else 5
    if tag in OTHER:
        restart[:]=0
        gap[:]=60
    side=rng.choice([-1.,1.],n)
    peak=side*U(.052,.11)
    resume=side*U(.022,.095)
    stop=L-restart-gap
    assert (stop[idle]-7>=48).all()
    for i in range(n):
        rows=slice(2*i,2*i+2)
        if idle[i]:
            u[rows,stop[i]-7:stop[i]]=peak[i]
            if names[i]=='preload':
                u[2*i+1,stop[i]-7:stop[i]]*=-1
            u[rows,stop[i]:L-restart[i]]=0.
            if restart[i]:
                u[rows,L-restart[i]:]=resume[i]*np.minimum(1.,np.arange(1,restart[i]+1)/5)
        else:
            u[rows,-5:]=resume[i]*np.linspace(.15,1.,5)
    event=np.where(idle,stop+(U(0,1)*gap).astype(int),L-rng.integers(1,65,n))
    event[names=='future']=L
    intervene(z,names,event,rng)
    noise=duplicate(rng.normal(size=(n,L,3))*SIGMA)
    return z,u,noise,library(seed,n),np.array([NAMES.index(k) for k in names]),gap,restart


def basic_paths(tag):
    return tuple(D/'p1'/f'{tag}.{side}.npz' for side in ('visible','teacher'))


def create(tag):
    seed,n,L=SET[tag]
    out=D/'meta'/f'{tag}.raw.json'
    vis,gold=basic_paths(tag)
    if out.is_file():
        m=get(out)
        assert m['visible']==sha(vis) and m['teacher']==sha(gold)
        return m
    start=time.perf_counter()
    z,u,eps,plans,labels,gap,restart = sample(tag)
    x,y,_=sim.propagate(z,u)
    rx=sim.receive(y,eps)
    np.testing.assert_array_equal(rx[::2,:48],rx[1::2,:48])
    np.testing.assert_array_equal(plans[::2],plans[1::2])
    wave,_=sim.forks(z,x,u[:,-1],L,plans)
    np.testing.assert_array_equal(wave[:,1,:2],wave[:,3,:2])
    if tag in ('future','acquire_future'):
        np.testing.assert_array_equal(rx[::2],rx[1::2])
        np.testing.assert_array_equal(u[::2],u[1::2])
    save(vis,commands=u,rx=rx,plans=plans)
    save(gold,param=z,end=x,past=y[...,:6].astype('f'),truth=wave[...,:6].astype('f'),
         kind=labels,gap=gap,restart=restart)
    result=dict(tag=tag,seed=seed,parents=n,frames=L,visible=sha(vis),teacher=sha(gold),
                sources=sign(__file__,sim.__file__,p1m.__file__,sim.teacher.__file__),
                counts=np.bincount(labels,minlength=len(NAMES)).tolist(),seconds=time.perf_counter()-start)
    write(out,result)
    print(tag,n,L,time.strftime('%T'),flush=True)
    return result


def verify_distinct():
    known={}
    for k in SET:
        path=basic_paths(k)[0]
        data=load(path,'commands','rx')
        for j in range(0,len(data['rx']),2):
            key=digest_arrays(data['commands'][j,:48],data['rx'][j,:48])
            if key in known:
                raise ValueError((k,j,known[key]))
            known[key]=(k,j)
    return dict(unique_initial_histories=len(known),blocks=len(SET))


if __name__=='__main__':
    if sys.argv[1]=='verify':
        write(D/'results'/'distinct.json',verify_distinct())
    elif sys.argv[1]=='pilot':
        check=sim.check_reference()
        create('pilot')
        write(D/'results'/'simulator.json',check)
    else:
        for k in sys.argv[1:]:
            create(k)
