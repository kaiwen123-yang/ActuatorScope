"""Paired complete epochs on two history lengths. All decisions about splits precede scoring."""
import os
import sys
import math
import time
import fcntl
from pathlib import Path

import torch as t
import numpy as np

from base37 import D, RUN, SCALE, SEEDS, TOP, sign, sha, get, write, load
from draw37 import TRAIN, SET, basic_paths
import bank37
import motor37 as model
import objective37 as loss

FIELDS=('context','coast','rx','evidence','taps','plans')
BATCH=512
STEPS=24
LOGS=D/'models'


def key(name,seed,epochs=STEPS,blocks=48,dim=576):
    return f'{name}_{seed}_{epochs}_{blocks}_{dim}'


def setup(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=True
    t.backends.cudnn.allow_tf32=True
    t.cuda.set_per_process_memory_fraction(float(os.environ.get('R37_FRACTION','.19')))


def artifact(path,content):
    tmp=path.with_suffix('.part'+str(os.getpid()))
    t.save(content,tmp)
    tmp.replace(path)


def data(tag):
    assert tag in ['pilot','valid',*TRAIN],tag
    b=bank37.path(tag)
    v=basic_paths(tag)[1]
    assert get(D/'meta'/f'{tag}.raw.json')['teacher']==sha(v)
    assert get(b.with_suffix('.json'))['sha']==sha(b)
    inputs=load(b,*FIELDS)
    hidden=load(v,'past','truth')
    arrays=[inputs[k] for k in FIELDS]+[hidden['past'][:,48:]/SCALE,hidden['truth']/SCALE]
    return tuple(t.from_numpy(np.ascontiguousarray(a,dtype='f')) for a in arrays)


def read_set(tags):
    if not tags:
        raise ValueError('missing sequence length')
    slots=[]
    for i,k in enumerate(tags):
        row=data(k)
        n=len(row[0])
        if not slots:
            slots=[t.empty((len(tags)*n,*a.shape[1:]),dtype=a.dtype) for a in row]
        for a,b in zip(slots,row):
            a[i*n:(i+1)*n].copy_(b)
    return slots


def source(spec):
    names=[*TRAIN[:spec['blocks']],'valid','pilot']
    return dict(spec=spec,version=sign(__file__,model.__file__,loss.__file__),
                inputs={k:[get(bank37.path(k).with_suffix('.json'))['sha'],
                           get(D/'meta'/f'{k}.raw.json')['teacher']] for k in names})


@t.no_grad()
def verify(m,batch):
    """Perturbations of future trajectories never feed the historical update."""
    c,x,rx,e,z,p=(a[:8].cuda() for a in batch[:6])
    m.eval()
    out=m(c,x,rx,e,z,p)
    assert all(t.isfinite(y).all() for y in out)
    t.testing.assert_close(out[3].sum(1),t.ones_like(out[3][:,0]),atol=2e-6,rtol=0.)
    alt=p.clone()
    alt[:,:,5:]*=-.7
    perturbed=m(c,x,rx,e,z,alt)
    early=t.max(abs(perturbed[1][:,:,:5]-out[1][:,:,:5]))
    t.testing.assert_close(perturbed[1][:,:,:5],out[1][:,:,:5],atol=2e-4,rtol=1e-4)
    t.testing.assert_close(out[1][:,1,:2],out[1][:,3,:2],atol=2e-4,rtol=1e-4)
    future=rx.clone()
    future[:,31:]*=4.
    forced=m(c,x,future,e,z,p)
    t.testing.assert_close(out[0][:,:32],forced[0][:,:32],atol=2e-4,rtol=1e-4)
    order=[3,5,0,6,2,1,4,7]
    perm=m(c,x,rx,e,z,p[:,order])
    t.testing.assert_close(out[1][:,order],perm[1],atol=3e-4,rtol=1e-4)
    state=m.read(c,x,rx,e,z)
    seq=[]
    u,phys=model.standardize(p[:,0])
    for i in range(10):
        state,value=m.advance_worlds(state,u[:,i] if m.separate else u[:,i,:1],phys[:,i])
        if m.separate:
            value=model.weighted(m.forecast_weights(state),value)
        else:
            value=value[:,0]
        seq.append(value)
    reload=t.stack(seq,1)
    t.testing.assert_close(reload,out[1][:,0],atol=.0004,rtol=.0003)
    m.train()
    return dict(prefix=float(early),causal=True,permuted=True,restart=float(abs(reload-out[1][:,0]).max()))


def train_step(m,batch,div):
    with t.autocast('cuda',dtype=t.bfloat16):
        output=m(*batch[:6])
    scalar,items=loss.score(m,output,*batch[6:])
    (scalar/div).backward()
    return items


def graph_step(m,b,div):
    """Share persistent parameter grad buffers across the 112 and 176 packet graphs."""
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):
            m.zero_grad(set_to_none=False)
            train_step(m,b,div)
    t.cuda.current_stream().wait_stream(stream)
    grads=[p.grad.data_ptr() for p in m.parameters() if p.grad is not None]
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=stream):
        piece=train_step(m,b,div)
    assert grads==[p.grad.data_ptr() for p in m.parameters() if p.grad is not None]
    def replay():
        g.replay()
        return piece.clone()
    return replay


def micro(mode):
    return 128 if mode=='direct37' else 256 if mode=='gru37' else 512


def materialize(m,x):
    size=micro(m.mode)
    assert BATCH%size==0
    slab=[a[:size].cuda() for a in x]
    assert len(slab[0])==size
    replay=graph_step(m,slab,BATCH//size)
    pinned=[t.empty_like(a[:size],pin_memory=True) for a in x]
    event=t.cuda.Event()
    def step(indices):
        reports=[]
        for row in indices.split(size):
            event.synchronize()
            for src,tmp,dst in zip(x,pinned,slab):
                t.index_select(src,0,row,out=tmp)
                dst.copy_(tmp,non_blocking=True)
            event.record()
            reports.append(replay())
        return t.stack(reports).mean(0)
    return step


@t.no_grad()
def evaluate(m,x):
    m.eval()
    metrics=[]
    for rows in zip(*(z.split(128)for z in x)):
        arrays=[a.cuda()for a in rows]
        metric=loss.score(m,m(*arrays[:6]),*arrays[6:])[1]
        metrics.append(metric)
    m.train()
    v=t.stack(metrics).mean(0)
    assert t.isfinite(v).all()
    return v.tolist()


def test(mode,dim=576):
    setup(6100)
    m=model.build(mode,dim).cuda()
    a=data('train00')
    b=data('train02')
    check=verify(m,a)
    opt=t.optim.AdamW(m.parameters(),lr=.00025,fused=True)
    start=time.perf_counter()
    op=[materialize(m,s) for s in [a,b]]
    times=[]
    idx=t.arange(BATCH)
    r=[]
    for i in range(10):
        m.zero_grad(set_to_none=False)
        clk=time.perf_counter()
        metric=op[i%2](idx)
        norm=t.nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
        opt.step()
        values=t.cat((metric,norm[None]))
        assert t.isfinite(values).all() and norm>0
        times.append(time.perf_counter()-clk)
        r.append(values.tolist())
    after=verify(m,a)
    peak=t.cuda.max_memory_allocated()/2**20
    rec=dict(architecture=mode,params=model.count(m),width=dim,run=check,after=after,curve=r,
             seconds=time.perf_counter()-start,median=float(np.median(times[2:])),peak_mib=peak,
             code=sign(__file__,model.__file__,loss.__file__))
    write(D/'meta'/f'test_{mode}_{dim}.json',rec)
    print(mode,'params',model.count(m),'peak MiB',round(peak),'time',rec['seconds'],
          'per step',rec['median'],'train',r[-1],flush=True)


def schedule(seed,epoch,blocks):
    rng=np.random.default_rng([seed,epoch,3700])
    order=[]
    for length in [160,224]:
        n=sum(SET[k][1]for k in TRAIN[:blocks] if SET[k][2]==length)
        parents=rng.permutation(n).reshape(-1,BATCH//2)
        idx=(2*parents[:,:,None]+np.arange(2)).reshape(-1,BATCH)
        assert np.array_equal(np.sort(idx.ravel()),np.arange(n*2))
        order.extend((length,t.from_numpy(v)) for v in idx)
    rng.shuffle(order)
    return order


def load_model(token):
    f=LOGS/(token+'.pt')
    r=get(f.with_suffix('.json'))
    assert sha(f)==r['sha']
    z=t.load(f,map_location='cpu',weights_only=True)
    spec=z['recipe']['spec']
    assert z['recipe']==r['recipe'] and z['curve']==r['curve']
    m=model.build(spec['mode'],spec['dim'])
    m.load_state_dict(z['weights'])
    return m.cuda().eval()


def trial(mode,seed,epochs=STEPS,blocks=48,dim=576):
    assert seed in SEEDS and mode in model.MODES and 3<=blocks<=len(TRAIN)
    name=key(mode,seed,epochs,blocks,dim)
    final=LOGS/(name+'.pt')
    check=LOGS/(name+'.resume')
    spec=dict(mode=mode,seed=seed,epochs=epochs,blocks=blocks,dim=dim,batch=BATCH)
    recipe=source(spec)
    lock=(D/'state'/(name+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    setup(seed)
    if final.with_suffix('.json').is_file():
        assert get(final.with_suffix('.json'))['recipe']==recipe
        load_model(name)
        return
    pilot=get(D/'meta'/f'test_{mode}_{dim}.json')
    assert pilot['code']==recipe['version']
    m=model.build(mode,dim).cuda()
    opt=t.optim.AdamW(m.parameters(),lr=.00048,weight_decay=.01,fused=True)
    curve=[]
    if check.exists():
        z=t.load(check,map_location='cpu',weights_only=True)
        assert z['recipe']==recipe
        m.load_state_dict(z['weights'])
        opt.load_state_dict(z['optimizer'])
        curve=z['curve']
        if len(curve)==epochs:
            assert z['steps']==epochs*blocks*2048//BATCH
            z.pop('optimizer')
            z['isolation']=verify(m,data('valid'))
            artifact(final,z)
            z.pop('weights')
            write(final.with_suffix('.json'),dict(**z,sha=sha(final)))
            load_model(name)
            return
        del z
    elapsed=curve[-1]['seconds'] if curve else 0.
    data_by_length={k:read_set([s for s in TRAIN[:blocks]if SET[s][2]==k])for k in [160,224]}
    validation=data('valid')
    steps=blocks*2048//BATCH
    total=epochs*steps
    print('INPUT',name,steps,total,'start epoch',len(curve),flush=True)
    ops={k:materialize(m,x)for k,x in data_by_length.items()}
    t.cuda.synchronize()
    start=time.perf_counter()
    for e in range(len(curve),epochs):
        records=[]
        order=schedule(seed,e,blocks)
        assert len(order)==steps
        for j,(length,idx) in enumerate(order):
            step=e*steps+j
            warm=min((step+1)/160.,1.)
            opt.param_groups[0]['lr']=.00048*warm*(.055+.4725*(1.+math.cos(math.pi*step/total)))
            m.zero_grad(set_to_none=False)
            stats=ops[length](idx)
            norm=t.nn.utils.clip_grad_norm_(m.parameters(),2.,foreach=True)
            opt.step()
            records.append(t.cat((stats,norm[None])))
        tr=t.stack(records)
        assert t.isfinite(tr).all() and tr[:,-1].min()>0
        val=evaluate(m,validation)
        curve.append(dict(epoch=e+1,train=tr.mean(0).tolist(),valid=val,seconds=elapsed+time.perf_counter()-start))
        print('EPOCH',e+1,'effect',round(val[1],5),'interaction',round(val[2],5),
              'absolute',round(val[3],5),'seconds',round(curve[-1]['seconds'],2),
              'MiB',t.cuda.max_memory_allocated()//2**20,flush=True)
        package=dict(recipe=recipe,curve=curve,steps=step+1,params=model.count(m),
                     peak_mib=t.cuda.max_memory_allocated()//2**20)
        artifact(check,dict(**package,weights=m.state_dict(),optimizer=opt.state_dict()))
        if e+1==epochs:
            assert source(spec)==recipe
            test_result=verify(m,validation)
            package['isolation']=test_result
            artifact(final,dict(**package,weights=m.state_dict()))
            write(final.with_suffix('.json'),dict(**package,sha=sha(final)))
            load_model(name)



if __name__=='__main__':
    if sys.argv[1]=='test':
        test(sys.argv[2],*map(int,sys.argv[3:]))
    else:
        trial(sys.argv[1],*map(int,sys.argv[2:]))
