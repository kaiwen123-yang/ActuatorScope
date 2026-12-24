"""Frozen B4 estimates. Keep the open controls, held-out laws and returned control separate."""
import sys
import numpy as np
import torch as t
from pathlib import Path
from functools import lru_cache

from base37 import D,TOP,SCALE,sha,get,write,load,save,sign,digest_arrays,rms,metrics,pair,delta,SEEDS
import query_fit37 as fit
from query_fit37 import q,Q
from query_data37 import HELD,TEST
from comparison37 import contrast,summarize
import laws37

RULES=('normal','flush','uniform','mass','state','unpaired','full')


def build(mode,seed):
    if mode in q.NAMES:
        return fit.acquire(mode,seed)
    return q.Query(mode,fit.tr.load_model(fit.tr.key('port',seed))).cuda().eval()


@t.inference_mode()
def predict(m,b):
    n=len(b['s'])
    state,w=m.assimilate(b)
    # Posterior mass is the same for all interventions from the same query.
    t.testing.assert_close(w.sum((1,2)),t.ones_like(w[:,0,0]),atol=3e-6,rtol=0.)
    opened=m.open(state,b)
    controlled=m.controlled(state,b)
    held=m.controlled(state,b,laws37.config(HELD,'cuda')[None].expand(n,-1,-1))
    def summarize_path(y):
        return (y*w[:,None,:,:,None,None]).sum((2,3))
    a=summarize_path(opened)*m.scales
    p=summarize_path(controlled)
    z=summarize_path(held)
    t.testing.assert_close(p[:,:,0,0]*.08,b['first'],rtol=1.e-6,atol=1.e-6)
    t.testing.assert_close(held[:,:,:,:,0,0],held[:,:,:1,:1,0,0].expand(-1,-1,2,8),rtol=1.e-6,atol=1.e-6)
    def estimate(y,ref):
        bills=fit.price(y[...,1:],ref[:,None,None,None])
        return (bills*w[:,None,:,:,None]).sum((2,3))
    c=estimate(controlled,b['ref'][:,:10])
    h=estimate(held,b['ref'])
    diff=c-c[:,:1]
    feasible=(diff[...,1:]<=1.e-7).all(-1)&(diff[...,0]<-.01)
    feasible[:,0]=True
    chosen=t.where(feasible,c[...,0],t.inf).argmin(-1)
    return dict(open=a,feedback=z[...,1:]*m.scales,command=z[...,0]*.08,
                price=c,held_price=h,action=chosen,mass=w,
                first=p[...,0,0]*.08)


def score(z,truth,b):
    ref=b['ref'].numpy().astype('d')
    ordinary=truth['open'].astype('d')
    error=(z['open'][...,3]-ordinary[...,3])*1000.
    effects=error[:,1:]-error[:,:1]
    future=truth['held']
    f=z['feedback']
    np.testing.assert_allclose(z['command'][:,:,0],future[:,:,0,0],rtol=1.e-5,atol=1.e-6)
    # Future exogenous pulses can collapse to the same command after saturation;
    # evaluate only actual edits for the takeover rate.
    dev=truth['dev'].astype('d')
    np.testing.assert_allclose(z['first'],dev[:,:,0,0],rtol=1.e-5,atol=1.e-6)
    perf=metrics(future[...,4:7],ref[:,None])
    bill=metrics(dev[...,4:7],ref[:,None,:10])
    actual=delta(bill)
    selected=z['action']
    ix=np.arange(len(selected))
    changes=actual[ix,selected]
    fine=truth['dense']
    changed=abs(dev[ix,selected,0,0]-dev[:,0,0,0])>1.e-7
    rise=(changes[:,1:]>1.e-7).any(-1)
    continuous=((fine[ix,selected]-fine[:,0])>1.e-7).any(-1)
    forecast=delta(z['price'])
    available=(actual[...,1:]<=1.e-7).all(-1)&(fine<=fine[:,:1]+1.e-7).all(-1)
    best=np.where(available,actual[...,0],-np.inf).max(-1)
    safe_gain=np.where(continuous|rise,0.,changes[:,0])
    return dict(effect=pair(rms(effects,(1,2))),absolute=pair(rms(error,(1,2))),
                interaction=rms(effects[1::2]-effects[::2],(1,2)),
                q600=pair(1000*rms(f[...,3]-future[...,4],(1,2))),
                command=pair(1000*rms(z['command']-future[...,0],(1,2))),
                performance=pair(abs(z['held_price'][...,0]-perf[...,0]).mean(1)),
                law_regret=pair(perf[ix,z['held_price'][...,0].argmin(1),0]-perf[...,0].min(1)),
                gain=pair(changes[:,0]),command_change=pair(changed.astype(float)),
                failed=(continuous|rise).reshape(-1,2).any(1).astype(float),
                safe_gain=pair(safe_gain),feasible_best=pair(best),
                harm=(changes[:,0]<-1.e-7).reshape(-1,2).any(1).astype(float),
                value_error=pair(abs(forecast[:,1:,0]-actual[:,1:,0]).mean(1)),
                refreshed=pair(z['mass'][:,1].sum(1)))


def one(mode,seed):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    m=build(mode,seed)
    hashes={}
    for tag in TEST:
        b=fit.train_fields(seed,tag)
        name=f'{mode}_{seed}_{tag}.npz'
        f=Q/'pred'/name
        if f.with_suffix('.json').exists():
            meta=get(f.with_suffix('.json'))
            assert sha(f)==meta['prediction'] and meta['source']==sha(__file__)
            z=load(f)
        else:
            rows=[]
            for i in range(0,len(b['s']),256):
                x=fit.move({k:v[i:i+256]for k,v in b.items()})
                vals=predict(m,x)
                rows.append({k:v.cpu().numpy()for k,v in vals.items()})
            z={k:np.concatenate([r[k]for r in rows])for k in rows[0]}
            assert all(np.isfinite(a).all()for a in z.values())
            save(f,**z)
            meta=dict(prediction=sha(f),source=sha(__file__),input=sha(Q/'estimate'/(tag+'.npz')),
                      state=sha(q.encode_path(seed,tag)),model=sha(fit.model_path(mode,seed))
                      if mode in q.NAMES else get(q.encode_path(seed,tag).with_suffix('.json'))['weight'])
            write(f.with_suffix('.json'),meta)
        teacher=Q/'teachers'/(tag+'.npz')
        assert sha(teacher)==get(teacher.with_suffix('.json'))['sha']
        result=score(z,load(teacher),b)
        assert all(a.shape==(256,) and np.isfinite(a).all()for a in result.values())
        slim=Q/'scores'/name
        save(slim,**result)
        hashes[tag]=sha(slim)
        print('lock',mode,seed,tag,flush=True)
    write(Q/'scores'/f'{mode}_{seed}.json',dict(files=hashes,source=sha(__file__)))


@lru_cache(None)
def read(mode,tag):
    arrays=[]
    for seed in SEEDS:
        f=Q/'scores'/f'{mode}_{seed}_{tag}.npz'
        assert get(Q/'scores'/f'{mode}_{seed}.json')['files'][tag]==sha(f)
        arrays.append(load(f))
    return {k:np.stack([r[k]for r in arrays])for k in arrays[0]}


def table():
    group=[];seeds=[];tests=[]
    fields=['effect','q600','gain','failed']
    for a,b in [('ordinary',TEST[:8]),('heavy',TEST[8:])]:
        data={}
        for m in RULES:
            series=[read(m,k)for k in b]
            data[m]={k:np.concatenate([r[k]for r in series],1)for k in series[0]}
            for tag,values in zip(b,series):
                group.append(dict(model=m,group=a,dataset=tag,age=q.FLOW[tag][2]-152,
                                  parents=256,**{k:v.mean()for k,v in values.items()}))
            for i,s in enumerate(SEEDS):
                seeds.append(dict(model=m,group=a,seed=s,parents=2048,
                                  **{k:v[i].mean()for k,v in data[m].items()}))
        for m in RULES[:-1]:
            for k in fields:
                x=data['full'][k]-data[m][k]
                if k!='gain':
                    x=-x
                tests.append(dict(other=m,group=a,field=k,
                          same_direction=int((x.mean(1)>0).all()),**contrast(x.mean(0),48)))
    assert len(tests)==48
    summarize(Q/'report',dict(query_conditions=group,query_seeds=seeds,query_primary=tests))


if __name__=='__main__':
    if sys.argv[1]=='table':
        table()
    else:
        one(sys.argv[1],int(sys.argv[2]))
