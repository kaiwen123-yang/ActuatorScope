"""Asynchronous decision prefixes. Different physical parents at each of eight update phases."""
from pathlib import Path
import sys
import numpy as np
import torch as t

from base37 import D,SCALE,SIGMA,load,save,get,sha,write,sign,digest_arrays
import cadence37 as cad
import readout37 as first
import draw37 as source
import plant37 as sim
import bank37
import fit37
import laws37 as law
from transfer37 import HELD

Q=D/'query'
TRAIN=[f'learn{i:02}'for i in range(24)]
TEST=[f'probe{i:02}'for i in range(16)]
FLOW={'demo':(3700019,48,157,'id'),'validation':(3701066,512,156,'id'),
      **{k:(3700400+i,512,153+i%8,'id')for i,k in enumerate(TRAIN)},
      **{k:(3701340+i,256,153+i%8,'id'if i<8 else'challenge')for i,k in enumerate(TEST)}}
H=10


def draw(tag):
    seed,n,L,family=FLOW[tag]
    # Use a random mixture even in the heavy panel. No identifier enters the estimator.
    original=source.SET[family]
    source.SET[family]=seed,n,160
    try:
        z,u,noise,p,labels,gap,restart=source.sample(family)
    finally:
        source.SET[family]=original
    rng=np.random.default_rng([seed,3786])
    typ=np.array(source.NAMES)[labels]
    idle=np.isin(typ,['preload','idle_load','idle_mix'])
    moving=np.isin(typ,['load','dry','gear','mix','clock'])
    # Draw the original fixed calibration family and re-align the final five
    # issued motion commands. Idle pulses are replaced below, never cropped.
    u=np.concatenate([u[:,:L-5],u[:,-5:]],1)
    noise=noise[:,:L]
    z[1::2,16][moving]-=160-L
    late=moving&(rng.random(n)<.75)
    z[1::2,16][late]=L-rng.integers(1,11,n)[late]
    if idle.any():
        # End after 0 to 8 fresh packets, with a common restart direction.
        side=rng.choice([-1.,1.],n)
        peak=side*rng.uniform(.052,.11,n)
        depth=rng.choice([8,24,48,60,80,90],n)
        seen=rng.integers(0,9,n)
        amplitude=side*rng.uniform(.025,.096,n)
        _,baseline=source.excitation(seed,n,L)
        for i in np.flatnonzero(idle):
            start=L-seen[i]-depth[i]
            assert start>=55
            rows=slice(2*i,2*i+2)
            u[rows]=baseline[i]
            u[rows,start-7:start]=peak[i]
            if typ[i]=='preload':
                u[2*i+1,start-7:start]*=-1
            else:
                z[2*i+1,16]=rng.integers(start,start+depth[i])
            u[rows,start:L-seen[i]]=0.
            if seen[i]:
                u[rows,L-seen[i]:]=amplitude[i]*np.minimum(np.arange(1,seen[i]+1)/5,1.)
        gap[idle]=depth[idle]
        restart[idle]=seen[idle]
    x,y,_=sim.propagate(z,u)
    r=sim.receive(y,noise)
    np.testing.assert_array_equal(r[::2,:48],r[1::2,:48])
    goal=rng.choice([-1,1],n)*rng.uniform(.018,.072,n)
    goal[rng.random(n)<.4]=0.
    ref=source.duplicate(goal)[:,None]*np.minimum(1.,np.arange(1,31)[None]/4.)
    ref[:,11:]-=source.duplicate(goal)[:,None]*np.minimum(1.,np.arange(1,20)[None]/5.)*1.5
    ref[:,21:]+=source.duplicate(goal)[:,None]*np.minimum(1.,np.arange(1,10)[None]/5.)*.5
    a,_=law.reference_action(law.CONTINUE,r[:,-1],ref[:,0],0.,u[:,-1])
    v=first.RATIOS
    lo=np.maximum(-.15,u[:,-1]-law.CONTINUE.slew)
    hi=np.minimum(.15,u[:,-1]+law.CONTINUE.slew)
    options=a[:,None]+np.where(v<0,(a-lo)[:,None],(hi-a)[:,None])*v
    return dict(z=z,u=u,r=r,x=x,open=p,ref=ref,options=options,kind=labels,gap=gap,restart=restart)


def raw(tag):
    f=Q/'primary'/(tag+'.npz')
    if f.with_suffix('.json').exists():
        assert get(f.with_suffix('.json'))['sha']==sha(f)
        return
    data=draw(tag)
    # Only the following four arrays enter identification. The reader also checks this at load time.
    save(f,**{k:data[k] for k in ['u','r','ref','options','open']})
    h=Q/'hidden'/f.name
    save(h,**{k:data[k]for k in ['x','z','kind','gap','restart']})
    write(f.with_suffix('.json'),dict(sha=sha(f),hidden=sha(h),spec=FLOW[tag],source=sha(__file__)))
    print('draw',tag,FLOW[tag],flush=True)


def primary(tag):
    f=Q/'primary'/(tag+'.npz')
    assert get(f.with_suffix('.json'))['sha']==sha(f)
    return load(f)


def disjoint():
    used=set()
    def install(u,r):
        for x,y in zip(u[::2],r[::2]):
            k=digest_arrays(x[:48],y[:48])
            assert k not in used
            used.add(k)
    for k in FLOW:
        z=primary(k)
        install(z['u'],z['r'])
    count=len(used)
    for k in source.SET:
        z=load(source.basic_paths(k)[0],'commands','rx')
        install(z['commands'],z['rx'])
    for f in sorted((D/'tasks').glob('*.observe.npz')):
        z=load(f,'cmd','packet')
        install(z['cmd'],z['packet'])
    z=load(D/'cross/common.npz','commands','rx')
    install(z['commands'],z['rx'])
    z=load(D/'readout/initial.npz','u0','r0')
    install(z['u0'],z['r0'])
    write(Q/'disjoint.json',dict(query=count,total=len(used),panels=FLOW))


def prepare(tag):
    f=Q/'estimate'/(tag+'.npz')
    if f.with_suffix('.json').exists():
        assert get(f.with_suffix('.json'))['sha']==sha(f)
        return
    v=primary(tag)
    u,r=v['u'],v['r']
    c=fit37.calibration(u,r)
    x=cad.features(c,u,r,v['open'])
    # The two copies differ only in the handling of the unfinished interval.
    before=bank37.observe(c,u,r)
    fresh=cad.partial(c,u,r)
    age=(u.shape[1]-49)%8+1
    if age==8:
        old=bank37.observe(c,u[:,:-8],r[:,:-8])
        _,end=bank37.roll(bank37.tensor(old['xs']),bank37.tensor(old['ms']),
                          bank37.tensor(old['delay']),bank37.tensor(u[:,None,-8:]))
        before=dict(xs=end[:,0].cpu().numpy(),ms=old['ms'])
    weighting,hold=first.held_out(c,u,r,x)
    arms=np.stack((before['xs'],fresh['xs']),1)
    models=np.stack((before['ms'],fresh['ms']),1)
    x.update(xs=arms,ms=models,delay=fresh['delay'],held=hold.astype('f'),
             packet=r[:,-1].astype('f'),ref=v['ref'].astype('f'),first=v['options'].astype('f'))
    for j in [0,1]:
        path=bank37.branch(dict(xs=arms[:,j],ms=models[:,j],delay=fresh['delay']),v['open'])
        np.testing.assert_array_equal(path,x[['before','after'][j]])
    save(f,**x)
    write(f.with_suffix('.json'),dict(sha=sha(f),age=age,
          visible=sha(Q/'primary'/f.name),source=sign(__file__,cad.__file__,first.__file__)))
    print('estimate',tag,age,flush=True)


def target(tag):
    f=Q/'teachers'/(tag+'.npz')
    if f.with_suffix('.json').exists():
        assert get(f.with_suffix('.json'))['sha']==sha(f)
        return
    data=primary(tag)
    h=Q/'hidden'/f.name
    assert get((Q/'primary'/f.name).with_suffix('.json'))['hidden']==sha(h)
    hidden=load(h)
    z=hidden['z']
    x=hidden['x']
    u=data['u']
    ref=data['ref']
    rng=np.random.default_rng([FLOW[tag][0],3787])
    noise=source.duplicate(rng.normal(size=(len(x)//2,30,3))*SIGMA)
    y,_=sim.forks(z,x,u[:,-1],len(u[0]),data['open'])
    def response(laws,steps,pulse):
        k=len(laws)
        tile=lambda v:np.repeat(v,k,0)
        state=tile(x)
        par=tile(z)
        packet=tile(data['r'][:,-1])
        prev=tile(u[:,-1])
        memory=np.zeros(len(prev))
        wave=[];amps=[]
        for j in range(steps):
            if j==0 and pulse:
                cmd=data['options'].reshape(-1)
            elif pulse:
                cmd,_=law.reference_action(law.CONTINUE,packet,tile(ref[:,j]),0.,prev)
            else:
                cmd=np.empty_like(prev)
                for b,value in enumerate(laws):
                    cmd[b::k],memory[b::k]=law.reference_action(value,packet[b::k],ref[:,j],memory[b::k],prev[b::k])
            state,raw,d=sim.propagate(par,cmd[:,None],state,prev,u.shape[1]+j,4,True)
            prev=cmd
            packet=sim.receive(raw[:,0],tile(noise[:,j]))
            wave.append(np.column_stack([cmd,raw[:,0,:6]]))
            amps.append(d[:,0,:4])
        seq=np.stack(wave,1).reshape(len(x),k,steps,7)
        dense=np.stack(amps,1).reshape(len(x),k,steps,4)
        measure=np.stack([dense[...,0].max(-1),np.sqrt(dense[...,1].mean(-1)),
                          dense[...,2].max(-1),np.sqrt(dense[...,3].mean(-1))],-1)
        return seq,measure
    seq,high=response([law.CONTINUE]*len(first.RATIOS),H,True)
    out=dict(open=y[...,:6].astype('f'),dev=seq.astype('f'),dense=high)
    if tag in TEST:
        out['held']=response(HELD,30,False)[0]
    save(f,**out)
    write(f.with_suffix('.json'),dict(sha=sha(f),source=sha(__file__),hidden=sha(h),
          observable=sha(Q/'primary'/f.name)))
    print('teacher',tag,len(x),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='disjoint':
        disjoint()
    else:
        for item in sys.argv[2:]:
            {'raw':raw,'prepare':prepare,'target':target}[sys.argv[1]](item)
