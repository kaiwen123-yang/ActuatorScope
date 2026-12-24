"""Budget matched 16-step forecast/feedback continuation. Reuses only training parents."""
import sys
import time
import math
import fcntl
from pathlib import Path
import torch as t
from base37 import D,SEEDS,write,sha,get,sign
import credit37 as c
from credit37 import tr,task

OUT=c.RUN/'models'


def recipe(m,seed,f):
    name=tr.key(m,seed)
    return dict(model=m,seed=seed,supervision=f,epochs=c.EPOCHS,batch=c.BATCH,
                blocks=c.COUNT,source=c.version(),trainer=sha(__file__),
                parent=get(tr.LOGS/(name+'.json'))['sha'],
                labels={k:get(task.path(k).with_suffix('.json'))['sha'] for k in (*task.TRAIN,'valid')})


@t.inference_mode()
def valid(m,values,scale,units):
    m.eval()
    # Every variant is evaluated inside the dev feedback loop here, irrespective of its training mode.
    metrics=[]
    for arrays in zip(*(x.split(256)for x in values)):
        row=[a.cuda()for a in arrays]
        _,items=c.objective(m,'closed',row,scale,units)
        metrics.append(items)
    m.train()
    result=t.stack(metrics).mean(0)
    assert t.isfinite(result).all()
    return result.tolist()


def load(mode,seed,family):
    f=OUT/(c.key(mode,seed,family)+'.pt')
    rec=get(f.with_suffix('.json'))
    assert rec['sha']==sha(f)
    model=tr.model.build(mode).cpu()
    saved=t.load(f,weights_only=True,map_location='cpu')
    assert saved['recipe']==rec['recipe'] and saved['curve']==rec['curve']
    model.load_state_dict(saved['weights'])
    return model.cuda().eval()


def train(mode,seed,family):
    assert mode in ('port','gru37') and seed in SEEDS and family in c.FAMILIES
    name=c.key(mode,seed,family)
    OUT.mkdir(exist_ok=True)
    f=OUT/(name+'.pt')
    keep=OUT/(name+'.resume')
    handle=(OUT/(name+'.lock')).open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scale,unit=c.setup(seed)
    spec=recipe(mode,seed,family)
    if f.with_suffix('.json').exists():
        assert get(f.with_suffix('.json'))['recipe']==spec
        load(mode,seed,family)
        return
    assert get(c.test_path(mode,'closed'))['source']==c.version()
    base=tr.key(mode,seed)
    net=tr.load_model(base).train()
    start=time.perf_counter()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,fused=True,weight_decay=.01)
    trace=[]
    if keep.exists():
        before=t.load(keep,weights_only=True,map_location='cpu')
        assert before['recipe']==spec
        net.load_state_dict(before['weights'])
        opt.load_state_dict(before['optimizer'])
        trace=before['curve']
        del before
    prior=trace[-1]['seconds'] if trace else 0.
    check=c.example('valid','closed')
    def finish():
        assert recipe(mode,seed,family)==spec
        verify=tr.verify(net,tr.data('pilot'))
        data=dict(recipe=spec,steps=c.EPOCHS*c.COUNT*2048//c.BATCH,
                  curve=trace,parameters=tr.model.count(net),isolation=verify)
        tr.artifact(f,dict(**data,weights=net.state_dict()))
        write(f.with_suffix('.json'),dict(**data,sha=sha(f)))
        load(mode,seed,family)
    if len(trace)==c.EPOCHS:
        finish()
        return
    sets={h:c.pool([k for k in task.TRAIN if task.data.SET[k][2]==h],family) for h in [160,224]}
    ops={h:c.prepare(net,values,mode,family,scale,unit)for h,values in sets.items()}
    t.cuda.synchronize()
    print('resume',name,len(trace),'prepared',time.perf_counter()-start,flush=True)
    start=time.perf_counter()
    epoch_steps=c.COUNT*2048//c.BATCH
    for epoch in range(len(trace),c.EPOCHS):
        stats=[]
        steps=tr.schedule(seed,epoch+tr.STEPS,c.COUNT)
        assert len(steps)==epoch_steps
        for j,(h,idx) in enumerate(steps):
            step=epoch*epoch_steps+j
            fraction=step/(c.EPOCHS*epoch_steps)
            opt.param_groups[0]['lr']=.00012*min((step+1)/48.,1.)*(.075+.4625*(1.+math.cos(math.pi*fraction)))
            net.zero_grad(set_to_none=False)
            metrics=ops[h](idx)
            norm=t.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            stats.append(t.cat([metrics,norm[None]]))
        train=t.stack(stats)
        assert t.isfinite(train).all() and train[:,-1].min()>0.
        val=valid(net,check,scale,unit)
        trace.append(dict(epoch=epoch+1,train=train.mean(0).tolist(),valid=val,
                          seconds=prior+time.perf_counter()-start,peak=t.cuda.max_memory_allocated()//2**20))
        print(name,'epoch',epoch+1,'seconds',round(trace[-1]['seconds'],2),'dev',
              ' '.join('%.5f'%x for x in val),flush=True)
        tr.artifact(keep,dict(recipe=spec,curve=trace,weights=net.state_dict(),optimizer=opt.state_dict()))
    finish()


if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]),sys.argv[3])
