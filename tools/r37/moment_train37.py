"""Train only the B6 future dynamics from a frozen, identically cached B1 observer."""
import math
import sys
import time
import torch as t
import numpy as np

from base37 import D,SEEDS,get,write,sha,sign
import moment_fit37 as fit
from moment_fit37 import data,ROOT,BATCH,EPOCHS,tr,mod

MODELS=ROOT/'models'


def path(name,seed):
    return MODELS/f'{name}_{seed}.pt'


def recipe(name,seed):
    assert name in mod.VERSIONS and seed in SEEDS
    pre=get(ROOT/f'pilot_{name}.json')
    assert pre['source']==fit.version()
    return dict(version=name,seed=seed,batch=BATCH,micro=fit.MICRO,epochs=EPOCHS,
        parent=get(tr.LOGS/(tr.key('port',seed)+'.json'))['sha'],training=sign(__file__),
        source=fit.version(),blocks={k:[get(data.files(k,s).with_suffix('.json'))['sha']
                        for s in (seed,0)] for k in data.GROUPS})


def fetch(name,seed):
    f=path(name,seed)
    mark=get(f.with_suffix('.json'))
    assert mark['sha']==sha(f) and mark['recipe']==recipe(name,seed)
    package=t.load(f,map_location='cpu',weights_only=True)
    assert package['recipe']==mark['recipe'] and package['curve']==mark['curve']
    net=mod.Moment(tr.load_model(tr.key('port',seed)),name)
    result=net.load_state_dict(package['correction'],strict=False)
    assert not result.unexpected_keys and all(k.startswith('port.')for k in result.missing_keys)
    return net.cuda().eval()


@t.no_grad()
def validate(net,b):
    net.eval()
    scores=[]
    for i in range(0,len(b['g']),fit.MICRO):
        x={k:v[i:i+fit.MICRO].cuda()for k,v in b.items()}
        scores.append(fit.objective(net,x)[1])
    vals=t.stack(scores).mean(0)
    assert t.isfinite(vals).all()
    return vals.tolist()


def load_train(seed):
    n=len(tr.TRAIN)*2048
    b={}
    for j,tag in enumerate(tr.TRAIN):
        slab=fit.fields(tag,seed)
        for k,x in slab.items():
            assert len(x)==2048
            if not j:
                b[k]=t.empty((n,*x.shape[1:]),dtype=x.dtype)
            b[k][2048*j:2048*(j+1)].copy_(x)
    print('rows',n,'MiB',sum(x.numel()*x.element_size()for x in b.values())//2**20,flush=True)
    return b


def order(epoch,seed):
    rng=np.random.default_rng([3700081,epoch,seed])
    n=len(tr.TRAIN)*1024
    idx=2*rng.permutation(n).reshape(-1,BATCH//2,1)+np.arange(2)
    assert np.array_equal(np.sort(idx.ravel()),np.arange(2*n))
    return t.from_numpy(idx.reshape(-1,BATCH))


def train(name,seed):
    net,params,opt=fit.setup(name,seed)
    spec=recipe(name,seed)
    MODELS.mkdir(parents=True,exist_ok=True)
    f=path(name,seed)
    resume=f.with_suffix('.resume')
    if f.with_suffix('.json').exists():
        fetch(name,seed)
        return
    curve=[]
    if resume.exists():
        last=t.load(resume,map_location='cpu',weights_only=True)
        assert last['recipe']==spec
        result=net.load_state_dict(last['correction'],strict=False)
        assert not result.unexpected_keys and all(k.startswith('port.')for k in result.missing_keys)
        opt.load_state_dict(last['optimizer'])
        curve=last['curve']
    validation=fit.fields('valid',seed)
    steps=len(tr.TRAIN)*2048//BATCH
    if len(curve)<EPOCHS:
        pool=load_train(seed)
        transact=fit.capture(net,pool)
        t.cuda.synchronize()
        start=time.perf_counter()
        offset=curve[-1]['seconds'] if curve else 0.
    for epoch in range(len(curve),EPOCHS):
        rows=[]
        for j,index in enumerate(order(epoch,seed)):
            it=steps*epoch+j
            lr=.00050*min(1.,(it+1)/96.)*(.04+.48*(1+math.cos(math.pi*it/(steps*EPOCHS))))
            opt.param_groups[0]['lr']=lr
            net.zero_grad(set_to_none=False)
            value=transact(index)
            norm=t.nn.utils.clip_grad_norm_(params,2.,foreach=True)
            opt.step()
            rows.append(t.cat((value,norm[None])))
        assert len(rows)==steps
        metrics=t.stack(rows)
        assert t.isfinite(metrics).all() and metrics[:,-1].min()>0.
        valid=validate(net,validation)
        record=dict(epoch=epoch+1,train=metrics.mean(0).tolist(),valid=valid,
                    seconds=offset+time.perf_counter()-start,peak=t.cuda.max_memory_allocated()//2**20)
        curve.append(record)
        print(name,seed,'epoch',epoch+1,'seconds',round(record['seconds'],2),
              'dev',*np.round(valid,5),flush=True)
        correction={k:v for k,v in net.state_dict().items() if not k.startswith('port.')}
        package=dict(recipe=spec,curve=curve,correction=correction,
                     steps=(epoch+1)*steps,parameters=sum(v.numel()for v in params))
        tr.artifact(resume,dict(**package,optimizer=opt.state_dict()))
    assert len(curve)==EPOCHS and spec==recipe(name,seed)
    final=t.load(resume,map_location='cpu',weights_only=True)
    final.pop('optimizer')
    final['isolation']=fit.check(net,validation)
    tr.artifact(f,final)
    final.pop('correction')
    write(f.with_suffix('.json'),dict(**final,sha=sha(f)))
    fetch(name,seed)


if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]))
