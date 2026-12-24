"""New synthetic feedback tasks after B2 registration. No reuse of P1/P2 scoring parents."""
import sys
import time
from pathlib import Path
import numpy as np
import torch as t

from base37 import D,TOP,SEEDS,SIGMA,rms,sha,write,load,save,get,sign,digest_arrays
import draw37 as source
import laws37 as laws
import plant37 as plant
import bank37 as bank
import fit37
import task37 as task
import control37 as sim
import cost37 as costs
import mpc37 as policy
import fitcredit37 as tune
import feedback37 as fb
from comparison37 import contrast,summarize

ROOT=D/'transfer'
TAGS={
  'smooth':(3701450,256,'id'),
  'stiff':(3701451,256,'challenge'),
  'stopped':(3701452,256,'restart'),
  'later':(3701453,256,'future'),
}
HELD=(laws.Law('F1',.21,.011,.3,.004,.039),laws.Law('F2',.37,.005,.90,.002,.062))
H=30
METHODS=['old','open','closed','actiononly','nocredit']


def check_different():
    seen=set()
    for k in TAGS:
        d=task.public(k)
        for x,r in zip(d['cmd'][::2],d['packet'][::2]):
            digest=digest_arrays(x[:48],r[:48])
            assert digest not in seen
            seen.add(digest)
    for k in source.SET:
        b=load(source.basic_paths(k)[0],'commands','rx')
        assert all(digest_arrays(u[:48],r[:48])not in seen for u,r in zip(b['commands'][::2],b['rx'][::2]))
    for k in task.TAGS:
        a=task.public(k)
        assert all(digest_arrays(u[:48],r[:48])not in seen for u,r in zip(a['cmd'][::2],a['packet'][::2]))
    c=load(D/'cross/common.npz','commands','rx')
    assert all(digest_arrays(u,r)not in seen for u,r in zip(c['commands'][::2],c['rx'][::2]))
    write(ROOT/'distinct.json',dict(n=len(seen),groups=TAGS))


def generate(tag):
    seed,n,kind=TAGS[tag]
    original=source.SET[kind]
    source.SET[kind]=(seed,n,160)
    try:
        z,u,eps,_,labels,_,_=source.sample(kind)
    finally:
        source.SET[kind]=original
    rng=np.random.default_rng([seed,3745])
    if tag=='later':
        z[1::2,16]=rng.integers(164,171,n)
    x,past,_=plant.propagate(z,u)
    packet=plant.receive(past,eps)
    if tag=='later':
        for v in (u,packet):
            np.testing.assert_array_equal(v[::2],v[1::2])
    cal=fit37.calibration(u,packet)
    b=bank.observe(cal,u,packet)
    j=np.arange(H)[None]
    amp=(rng.uniform(.03,.084,n)*rng.choice([-1.,1.],n))[:,None]
    f=rng.uniform(.21,.42,n)[:,None]
    wave=amp*np.sin(f*(j+1)+.003*j*j)*np.clip((20.-j)/5.,0.,1.)
    stop=np.minimum(1.,(j+1)/4.)-1.6*np.clip((j-6)/4.,0.,1.)+.6*np.clip((j-14)/4.,0.,1.)
    goal=np.where(np.arange(n)[:,None]%2,wave,amp*stop)
    ref=source.duplicate(goal).astype('f')
    noise=source.duplicate(rng.normal(size=(n,H,3))*SIGMA)
    observed,hidden=task.files(tag)
    save(observed,cmd=u,packet=packet,ref=ref,**b,**{'fit_'+k:v for k,v in cal.items()})
    save(hidden,z=z,x=x,noise=noise,past=past[...,3:6],labels=labels)
    write(task.ROOT/(tag+'.json'),dict(visible=sha(observed),truth=sha(hidden),
           seed=seed,parents=n,source=sign(__file__,source.__file__)))
    print('generated',tag,n,flush=True)


def net_for(name,seed,version):
    if version=='old':
        m=policy.loadnet(name,seed)
        if name in ('port','gru37'):
            p=tune.tr.LOGS/(tune.tr.key(name,seed)+'.pt')
        elif name=='equal':
            p=D.parent/'p1t'/'models'/f'equal_28_{seed}.pt'
        else:
            return None,'physics'
    else:
        m=tune.load(name,seed,version)
        p=tune.OUT/(tune.c.key(name,seed,version)+'.pt')
    return m,sha(p)


def path(name,seed,ver,tag):
    return ROOT/f'{name}_{seed}_{ver}'/(tag+'.npz')


@t.inference_mode()
def predict(name,seed,ver):
    m,weight=net_for(name,seed,ver)
    for tag in TAGS:
        data=task.public(tag)
        b={k:data[k]for k in ('xs','ms','delay','context','coast','evidence','rx','taps')}
        s=fb.tensor_bank(b)
        n=len(s['xs'])
        a=len(HELD)
        state=fb.history(m,s)
        target=bank.tensor(data['ref'])
        coeff=laws.config(HELD,'cuda')[None].expand(n,-1,-1).reshape(n*a,-1)
        clone=lambda v:fb.tiles(v,a)
        y=fb.closed(name,m,fb.branch_state(state,a),clone(s['xs']),clone(s['ms']),clone(s['delay']),
                    clone(bank.tensor(data['packet'][:,-1])),clone(target),coeff)
        y=y.unflatten(0,(n,a))
        mass=fb.weights(name,m,state)
        if y.shape[2]==1:
            mass=t.ones_like(mass[:,:1])
        if tag=='later':
            t.testing.assert_close(y[::2],y[1::2],atol=3.e-5,rtol=3.e-5)
        assert t.isfinite(y).all()
        f=path(name,seed,ver,tag)
        save(f,sequence=y.cpu().numpy(),mass=mass.cpu().numpy())
        write(f.with_suffix('.json'),dict(sha=sha(f),weight=weight,
              input=sha(task.files(tag)[0]),source=sign(__file__,fb.__file__,laws.__file__)))
        print('predict',tag,name,seed,ver,flush=True)


def reference(tag):
    # The forecast for the untrained physical prior has already been committed.
    locked=path('cloud',0,'old',tag)
    assert sha(locked)==get(locked.with_suffix('.json'))['sha']
    data=task.public(tag)
    s=[]
    full=[]
    for law in HELD:
        engine=task.Object(tag,slice(None))
        packet=data['packet'][:,-1]
        before=data['cmd'][:,-1]
        memory=np.zeros(len(packet))
        seq=[];dens=[]
        for j in range(H):
            u,memory=laws.reference_action(law,packet,data['ref'][:,j],memory,before)
            packet,y,c=engine.step(u,before)
            seq.append(np.column_stack([u,y[:,:6]]))
            dens.append(c)
            before=u
        s.append(np.stack(seq,1))
        full.append(np.stack(dens,1))
    f=ROOT/'objects'/(tag+'.npz')
    save(f,sequence=np.stack(s,1),dense=np.stack(full,1),reference=data['ref'])
    write(f.with_suffix('.json'),dict(sha=sha(f),source=sha(__file__)))
    print('object',tag)


def forecast_score(name,seed,ver,tag):
    f=path(name,seed,ver,tag)
    p=ROOT/'objects'/(tag+'.npz')
    rec=get(f.with_suffix('.json'))
    assert sha(f)==rec['sha'] and sha(task.files(tag)[0])==rec['input']
    assert sha(p)==get(p.with_suffix('.json'))['sha']
    z=load(f)
    g=load(p)
    y=z['sequence'].astype('d')
    mass=z['mass'].astype('d')
    truth=g['sequence']
    np.testing.assert_allclose(y[:,:,:,0,0],np.broadcast_to(truth[:,:,None,0,0],y.shape[:3]),atol=1.e-6)
    mu=(y*mass[:,None,:,None,None]).sum(2)
    error=mu-truth
    ph=costs.metrics(y[...,4:7],g['reference'][:,None,None,:])
    pt=costs.metrics(truth[...,4:7],g['reference'][:,None,:])
    pr=(ph*mass[:,None,:,None]).sum(2)
    peak=abs(pr-pt).mean(1)
    row=np.arange(len(pr))
    regret=pt[row,pr[...,0].argmin(-1),0]-pt[...,0].min(-1)
    return dict(q600=costs.pair(1000*rms(error[...,4],(1,2))),
                command=costs.pair(1000*rms(error[...,0],(1,2))),
                bill=costs.pair(peak),regret=costs.pair(regret))


def control(name,seed,ver,kind):
    model,weight=net_for(name,seed,ver)
    for tag in TAGS:
        f=ROOT/'decisions'/f'{name}_{seed}_{ver}_{kind}'/(tag+'.npz')
        if f.with_suffix('.json').exists():
            rec=get(f.with_suffix('.json'))
            assert rec['sha']==sha(f) and rec['source']==sha(__file__) and rec['weight']==weight
            continue
        data=task.public(tag)
        out=sim.execute(tag,name,model,kind,slice(None),data)
        if tag=='later':
            z=load(task.files(tag)[1],'z')['z']
            for idx,k in enumerate(z[1::2,16].astype(int)-160):
                np.testing.assert_allclose(out['trace'][2*idx,:k+1,0],out['trace'][2*idx+1,:k+1,0],atol=1e-6)
        save(f,**out)
        write(f.with_suffix('.json'),dict(weight=weight,sha=sha(f),source=sha(__file__),
                                         inputs=sha(task.ROOT/f'{tag}.json')))
        print('closed',tag,name,seed,ver,kind,round(float(out['runtime']),2),flush=True)


def run():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    role=sys.argv[1]
    if role=='data':
        for tag in TAGS:
            generate(tag)
        check_different()
    elif role=='truth':
        for tag in TAGS:
            reference(tag)
    else:
        name,seed,ver=sys.argv[2:5]
        if role=='predict':
            predict(name,int(seed),ver)
        elif role=='execute':
            control(name,int(seed),ver,sys.argv[5])
        else:
            raise ValueError(role)


if __name__=='__main__':
    run()
