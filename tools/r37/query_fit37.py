"""Train the query-time state update through the frozen shared transition on both control types."""
import fcntl
import sys
import time
import math
import torch as t
import torch.nn.functional as F
import numpy as np

from base37 import D,TOP,SCALE,SEEDS,load,get,write,sha,sign
import query_state37 as q
from query_state37 import Q,tr,TRAIN,TEST,DATA,FLOW
from objective37 import trajectory,consequences

FIELDS=('before','after','ref','first','packet','xs','ms','delay')
BATCH=512
MICRO=128
EPOCHS=16
FIT=(0,5,6,11,12)
ROOT=Q/'models'


def train_fields(seed,tag,training=False):
    f=q.encode_path(seed,tag)
    p=Q/'estimate'/f.name
    meta=get(f.with_suffix('.json'))
    assert meta['sha']==sha(f) and meta['bank']==sha(p)
    assert meta['weight']==get(tr.LOGS/(tr.key('port',seed)+'.json'))['sha']
    x=load(f,*DATA)
    x.update(load(p,*FIELDS))
    if training:
        assert tag in ('demo','validation',*TRAIN)
        gold=Q/'teachers'/f.name
        assert get(gold.with_suffix('.json'))['sha']==sha(gold)
        label=load(gold,'dev','open')
        x['first']=x['first'][:,FIT]
        x['dev']=label['dev'][:,FIT, :,1:]/SCALE
        x['open']=label['open']/SCALE
    return {k:t.from_numpy(np.ascontiguousarray(v,dtype='f')) for k,v in x.items()}


def move(x):
    return {k:a.cuda()for k,a in x.items()}


def load_train(seed):
    x={}
    for i,k in enumerate(TRAIN):
        a=train_fields(seed,k,True)
        for item,v in a.items():
            if i==0:
                x[item]=t.empty((len(TRAIN)*len(v),*v.shape[1:]))
            x[item][i*len(v):(i+1)*len(v)]=v
    return x


def price(v,ref):
    q0=80.*v[...,3]-1000.*ref
    shaft,i=v[...,4]*1.5,v[...,5]*1.7
    size=lambda x:(x.square().mean(-1)+1.e-9).sqrt()
    return t.stack([size(q0),i.abs().amax(-1),size(i),shaft.abs().amax(-1),size(shaft)],-1)


def interval(y,target,w,ref,unit):
    estimate=(y*w[:,None,:,:,None,None]).sum((2,3))
    difference=80*(estimate-target)[...,3]
    action=difference[:,1:]-difference[:,:1]
    double=action[1::2]-action[::2]
    effect=trajectory(action).mean()
    cross=trajectory(double).mean()
    raw=difference.abs().mean()
    fields=(estimate-target).abs().mean()
    bill=(price(y,ref[:,None,None,None])*w[:,None,:,:,None]).sum((2,3))
    actual=price(target,ref[:,None])
    gap=(consequences(bill)-consequences(actual))/unit
    return effect,cross,raw,fields,gap


def objective(m,b):
    opened,closed,w=m(b)
    effect,cross,absolute,channels,open_cost=interval(
        opened,b['open'],w,b['ref'][:,:10]*0.,m.port.units)
    r,p,a,q,c=interval(closed[...,1:],b['dev'],w,b['ref'][:,:10],m.port.units)
    cost=c.abs().mean()+.35*open_cost.abs().mean()
    steering=c[...,0].abs().mean()
    interaction=(c[::2]-c[1::2]).abs().mean()
    # The same update is used for every future command; never gate by the true event label.
    joint=effect+.42*absolute+1.3*channels+.95*r+.33*a+q+.8*cost+1.5*steering
    if m.mode!='unpaired':
        joint=joint+.4*cross+.28*p+.65*interaction
    return joint,t.stack([v.detach()for v in (joint,effect,cross,absolute,r,p,a,cost,steering,interaction)])


def capture(m,sample):
    x=move({k:v[:MICRO]for k,v in sample.items()})
    def step():
        with t.autocast('cuda',dtype=t.bfloat16):
            scalar,stats=objective(m,x)
        (scalar*(MICRO/BATCH)).backward()
        return stats
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(2):
            m.zero_grad(set_to_none=False)
            step()
    t.cuda.current_stream().wait_stream(stream)
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=stream):
        result=step()
    pinned={k:t.empty_like(v[:MICRO],pin_memory=True) for k,v in sample.items()}
    ready=t.cuda.Event()
    def run(indices,compiled=True):
        reports=[]
        for ix in indices.split(MICRO):
            ready.synchronize()
            for k in x:
                t.index_select(sample[k],0,ix,out=pinned[k])
                x[k].copy_(pinned[k],non_blocking=True)
            ready.record()
            if compiled:
                g.replay()
                reports.append(result.clone())
            else:
                reports.append(step())
        return t.stack(reports).mean(0)
    return run


def source():
    return sign(__file__,q.__file__,q.motor.__file__,q.cad.__file__,q.bank37.__file__)


def setup(mode,seed):
    tr.setup(seed)
    m=q.Query(mode,tr.load_model(tr.key('port',seed))).cuda()
    params=[p for p in m.parameters()if p.requires_grad]
    opt=t.optim.AdamW(params,lr=.00065,weight_decay=.008,fused=True)
    return m,params,opt


def pilot(mode):
    m,params,opt=setup(mode,6101)
    # Use a training block, never an evaluation parent, for optimizer and gradient checks.
    a=train_fields(6101,'learn00',True)
    op=capture(m,a)
    rows=[]
    for step in range(3):
        ix=t.arange(BATCH)+(step%2)*BATCH
        def once(replay):
            m.zero_grad(set_to_none=False)
            values=op(ix,replay)
            v=t.cat([z.grad.flatten()for z in params if z.grad is not None])
            return values,v
        x,y=once(True)
        u,v=once(False)
        t.testing.assert_close(x,u,rtol=1.e-4,atol=1.e-4)
        rel=float(t.linalg.norm(y-v)/t.linalg.norm(v))
        assert rel<.002 and t.isfinite(v).all()
        opt.step()
        rows.append([rel,float(x[0])])
    with t.no_grad():
        batch=move({k:v[:16]for k,v in a.items()})
        a0,b0,w0=m(batch)
        alt=dict(batch)
        alt['ref']=alt['ref'].clone()
        alt['ref'][:,4:]*=-1.
        alt['before']=alt['before'].clone()
        alt['before'][:,:,4:]*=-1.
        alt['open']=t.zeros_like(batch['open'])
        alt['dev']=t.zeros_like(batch['dev'])
        a1,b1,w1=m(alt)
        t.testing.assert_close(a0[:,:,:,:,:4],a1[:,:,:,:,:4])
        t.testing.assert_close(b0[:,:,:,:,:4],b1[:,:,:,:,:4])
        t.testing.assert_close(w0,w1)
        t.testing.assert_close(w0.sum((1,2)),t.ones_like(w0[:,0,0]))
        t.testing.assert_close(b0[:,:,:,:,0,0]*.08,batch['first'][:,:,None,None].expand(-1,-1,2,8))
    rec=dict(grad=rows,additional_parameters=sum(v.numel()for v in params),
             peak=t.cuda.max_memory_allocated()//2**20,source=source())
    write(Q/('pilot_'+mode+'.json'),rec)
    print(mode,rec,flush=True)


@t.inference_mode()
def evaluate(m,x):
    records=[]
    for start in range(0,len(x['s']),MICRO):
        b=move({k:v[start:start+MICRO]for k,v in x.items()})
        records.append(objective(m,b)[1])
    values=t.stack(records).mean(0)
    assert t.isfinite(values).all()
    return values.tolist()


def spec(mode,seed):
    return dict(mode=mode,seed=seed,version=source(),epochs=EPOCHS,batch=BATCH,
        parent=get(tr.LOGS/(tr.key('port',seed)+'.json'))['sha'],
        inputs={k:[get(q.encode_path(seed,k).with_suffix('.json'))['sha'],
                   get(Q/'teachers'/(k+'.json'))['sha']]for k in (*TRAIN,'validation')})


def model_path(mode,seed):
    return ROOT/f'{mode}_{seed}.pt'


def acquire(mode,seed):
    f=model_path(mode,seed)
    meta=get(f.with_suffix('.json'))
    assert meta['sha']==sha(f) and meta['recipe']==spec(mode,seed)
    raw=t.load(f,map_location='cpu',weights_only=True)
    net=q.Query(mode,tr.load_model(tr.key('port',seed)))
    result=net.load_state_dict(raw['correction'],strict=False)
    assert not result.unexpected_keys and all(k.startswith('port.')for k in result.missing_keys)
    return net.cuda().eval()


def train(mode,seed):
    assert mode in q.NAMES and seed in SEEDS
    ROOT.mkdir(exist_ok=True)
    f=model_path(mode,seed)
    ck=f.with_suffix('.resume')
    lock=f.with_suffix('.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    recipe=spec(mode,seed)
    if f.with_suffix('.json').exists():
        acquire(mode,seed)
        return
    assert get(Q/('pilot_'+mode+'.json'))['source']==source()
    m,params,opt=setup(mode,seed)
    curve=[]
    if ck.exists():
        saved=t.load(ck,map_location='cpu',weights_only=True)
        assert saved['recipe']==recipe
        m.load_state_dict(saved['correction'],strict=False)
        opt.load_state_dict(saved['optimizer'])
        curve=saved['curve']
    start=time.perf_counter()
    val=train_fields(seed,'validation',True)
    x=load_train(seed)
    op=capture(m,x)
    elapsed=curve[-1]['seconds']if curve else 0.
    steps=len(x['s'])//BATCH
    print(mode,seed,'prepared',len(curve),steps,time.perf_counter()-start,flush=True)
    start=time.perf_counter()
    for epoch in range(len(curve),EPOCHS):
        rng=np.random.default_rng([seed,epoch,3753])
        parents=rng.permutation(len(x['s'])//2)
        order=(2*parents[:,None]+np.arange(2)).reshape(steps,BATCH)
        logs=[]
        for j,idx in enumerate(order):
            step=epoch*steps+j
            rate=.00065*min(1.,(1+step)/48)*(.065+.4675*(1+math.cos(math.pi*step/(steps*EPOCHS))))
            opt.param_groups[0]['lr']=rate
            m.zero_grad(set_to_none=False)
            stats=op(t.from_numpy(idx))
            norm=t.nn.utils.clip_grad_norm_(params,2.,foreach=True)
            opt.step()
            logs.append(t.cat((stats,norm[None])))
        tensor=t.stack(logs)
        assert t.isfinite(tensor).all()
        v=evaluate(m,val)
        curve.append(dict(epoch=epoch+1,train=tensor.mean(0).tolist(),val=v,seconds=elapsed+time.perf_counter()-start))
        print(mode,seed,'epoch',epoch+1,'val',*[round(i,5)for i in v],'seconds',round(curve[-1]['seconds'],1),flush=True)
        tr.artifact(ck,dict(recipe=recipe,correction={k:v for k,v in m.state_dict().items()if not k.startswith('port.')},
                            optimizer=opt.state_dict(),curve=curve))
    saved=t.load(ck,map_location='cpu',weights_only=True)
    saved.pop('optimizer')
    tr.artifact(f,saved)
    write(f.with_suffix('.json'),dict(sha=sha(f),recipe=recipe,curve=curve,
        updates=steps*EPOCHS,peak=t.cuda.max_memory_allocated()//2**20))
    acquire(mode,seed)


if __name__=='__main__':
    if sys.argv[1]=='pilot':
        pilot(sys.argv[2])
    else:
        train(sys.argv[1],int(sys.argv[2]))
