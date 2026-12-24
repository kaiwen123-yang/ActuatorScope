"""New B6 development roots. Known commands, new feedback laws and controlled execution."""
import sys
import numpy as np
import torch as t
from base37 import D,SIGMA,load,save,sha,get,write,sign,digest_arrays
import plant37 as sim
import draw37 as draw
import fit37
import bank37 as bank
import laws37 as law

ROOT=D/'moments'/'fresh'
P1=('mixed','load','rest','move','long','exchange')
P2=('wave','weighted','joint_change','unannounced')
SPEC={**{key:(3701370+i,1024,224 if key=='long' else 160,family)
           for i,(key,family)in enumerate(zip(P1,('id','heavy','idle','post','long','truechange')))},
      **{key:(3701520+i,512,160,family)
           for i,(key,family)in enumerate(zip(P2,('feedback','challenge','restart','future')))}}
LAWS=(law.Law('L1',.11,.008,.45,.003,.044),
      law.Law('L2',.34,.014,.10,.006,.064),
      law.Law('L3',.23,.002,1.15,.0,.036))
H=50


def paths(tag):
    assert tag in SPEC
    return tuple(ROOT/f'{tag}_{k}.npz'for k in ('public','hidden','bank','feedback'))


def public(tag):
    f=paths(tag)[0]
    assert sha(f)==get(f.with_suffix('.json'))['visible']
    return load(f)


def hidden(tag):
    f,h=paths(tag)[:2]
    assert sha(h)==get(f.with_suffix('.json'))['hidden']
    return load(h)


def prepared(tag):
    f=paths(tag)[2]
    receipt=get(f.with_suffix('.json'))
    assert receipt['sha']==sha(f) and receipt['public']==sha(paths(tag)[0])
    return load(f)


def waveform(rng,n):
    tick=np.arange(H)[None]
    height=rng.uniform(.028,.083,(n,1))*rng.choice([-1.,1.],(n,1))
    start=np.clip((tick+1)/5.,0.,1.)
    end=np.clip((43-tick)/6.,0.,1.)
    goal=start-1.8*np.clip((tick-9)/7.,0.,1.)+1.35*np.clip((tick-25)/6.,0.,1.)
    oscillate=np.sin(rng.uniform(.12,.36,(n,1))*(tick+1)+.0027*tick*tick)*start
    return draw.duplicate(np.where(np.arange(n)[:,None]%2,goal,oscillate)*height*end).astype('f')


def generate(tag):
    seed,n,length,kind=SPEC[tag]
    old=draw.SET[kind]
    draw.SET[kind]=seed,n,length
    try:
        z,u,noise,plans,label,gap,restart=draw.sample(kind)
    finally:
        draw.SET[kind]=old
    rng=np.random.default_rng([seed,370085])
    if tag=='unannounced':
        z[1::2,16]=length+rng.integers(0,9,n)
    state,past,_=sim.propagate(z,u)
    rx=sim.receive(past,noise)
    np.testing.assert_array_equal(u[::2,:48],u[1::2,:48])
    np.testing.assert_array_equal(rx[::2,:48],rx[1::2,:48])
    # New intervention shapes. Replace two open controls without exposing latent parameters.
    t0=np.arange(10)[None]
    amp=draw.duplicate(rng.choice([-1.,1.],(n,1))*rng.uniform(.016,.076,(n,1)))
    plans[:,6]=amp*(np.cos(.41*t0)-.25*np.sin(.92*t0))
    plans[:,7]=amp*np.where(t0<3,-.6,np.where(t0<7,.88,-.2))
    np.testing.assert_array_equal(plans[::2],plans[1::2])
    ref=waveform(rng,n)
    future=draw.duplicate(rng.normal(size=(n,H,3))*SIGMA)
    if tag=='unannounced':
        for x in (rx,u,ref,future):
            np.testing.assert_array_equal(x[::2],x[1::2])
    f,h=paths(tag)[:2]
    save(f,cmd=u,packet=rx,open=plans,ref=ref)
    priv=dict(x=state,past=past[...,3:6],noise=future,z=z,label=label,gap=gap,restart=restart)
    if tag in P1:
        truth,_=sim.forks(z,state,u[:,-1],length,plans)
        priv['truth']=truth[...,:6].astype('f')
    save(h,**priv)
    write(f.with_suffix('.json'),dict(visible=sha(f),hidden=sha(h),spec=SPEC[tag],
           source=sign(__file__,draw.__file__,sim.__file__)))
    print(tag,n,length,flush=True)


def distinguish():
    seen=set()
    def add(u,r):
        for x,y in zip(u[::2],r[::2]):
            k=digest_arrays(x[:48].astype('d'),y[:48].astype('d'))
            assert k not in seen
            seen.add(k)
    for tag in draw.SET:
        v=load(draw.basic_paths(tag)[0],'commands','rx')
        add(v['commands'],v['rx'])
    for p in (D/'tasks').glob('*.observe.npz'):
        v=load(p,'cmd','packet')
        add(v['cmd'],v['packet'])
    for p in (D/'query'/'primary').glob('*.npz'):
        v=load(p,'u','r')
        add(v['u'],v['r'])
    for p,i,j in [(D/'cross/common.npz','commands','rx'),(D/'readout/initial.npz','u0','r0')]:
        v=load(p,i,j)
        add(v[i],v[j])
    before=len(seen)
    for tag in SPEC:
        v=public(tag)
        add(v['cmd'],v['packet'])
    assert len(seen)-before==8192
    write(ROOT/'distinct.json',dict(prior=before,new=len(seen)-before,total=len(seen),spec=SPEC,
          laws={v.name:list(v[1:])for v in LAWS},
          inputs={k:get(paths(k)[0].with_suffix('.json'))for k in SPEC}))


def prepare(tag):
    v=public(tag)
    u,r=v['cmd'],v['packet']
    fit=fit37.calibration(u,r)
    data=bank.observe(fit,u,r)
    data.update(plans=bank.branch(data,v['open']))
    if tag=='unannounced':
        for val in data.values():
            np.testing.assert_array_equal(val[::2],val[1::2])
    p=paths(tag)[2]
    save(p,**data,**{'fit_'+k:x for k,x in fit.items()})
    write(p.with_suffix('.json'),dict(sha=sha(p),public=sha(paths(tag)[0]),source=sign(__file__,bank.__file__,fit37.__file__)))
    print('bank',tag,len(u),flush=True)


def execute(tag,sub=4,cap=None):
    assert tag in P2
    v=public(tag)
    h=hidden(tag)
    n=cap or len(v['cmd'])
    k=len(LAWS)
    x=h['x'][:n]
    if sub!=4:
        x=sim.propagate(h['z'][:n],v['cmd'][:n],sub=sub)[0]
    x=np.repeat(x,k,0)
    params=np.repeat(h['z'][:n],k,0)
    prev=np.repeat(v['cmd'][:n,-1:],k,1)
    packet=np.repeat(v['packet'][:n,-1:],k,1)
    integral=np.zeros_like(prev)
    ref=v['ref'][:n].astype('d')
    seq=[];dense=[]
    for j in range(H):
        issued=np.empty_like(prev)
        for i,m in enumerate(LAWS):
            issued[:,i],integral[:,i]=law.reference_action(m,packet[:,i],ref[:,j],integral[:,i],prev[:,i])
        if tag=='unannounced':
            mask=h['z'][1:n:2,16]>=160+j
            np.testing.assert_array_equal(issued[::2][mask],issued[1::2][mask])
        x,y,d=sim.propagate(params,issued.reshape(-1,1),x,prev.reshape(-1),160+j,sub,True)
        obs=y[:,0].reshape(n,k,-1)
        seq.append(np.concatenate([issued[...,None],obs[...,:6]],-1))
        dense.append(d[:,0].reshape(n,k,-1))
        packet=sim.receive(obs,h['noise'][:n,None,j])
        prev=issued
    return dict(sequence=np.stack(seq,2),ref=ref,dense=np.stack(dense,2))


def reference(tag):
    p=paths(tag)[3]
    a=execute(tag)
    alt=execute(tag,8,64)
    diff=a['sequence'][:64,...,4]-alt['sequence'][...,4]
    save(p,**a)
    write(p.with_suffix('.json'),dict(sha=sha(p),parent=sha(paths(tag)[1]),source=sign(__file__,sim.__file__),
          half_trajectory_mrad=float(1000.*np.sqrt(np.mean(diff**2))),parents_checked=32))


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='distinct':
        distinguish()
    else:
        for name in sys.argv[2:]:
            {'raw':generate,'bank':prepare,'truth':reference}[sys.argv[1]](name)
