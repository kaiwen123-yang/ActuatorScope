"""Secondary equal-time test. Select a probe using only forecast effort and full tracking risk."""
import json,fcntl
import torch as t
import numpy as np
from scipy.stats import t as student
import p1r_value as v
import p1r_weakdata as wd
from p1r_score import D,d,A,C,tr,q,co,SCALE,read
from p1r_probe import convert
def source():return [co.sha(__file__),*wd.sig(),*v.sign()]
@t.inference_mode()
def before(model,a):
    state,prior,rank=v.choose_probe(model,a)
    n=len(prior)
    if model is None:pred=prior[...,1:7]*SCALE
    else:pred=model.forecast(state,convert(prior).flatten(1,2)).reshape(n,5,4,26,6).cpu().numpy()*SCALE
    world=a['bank'].transpose(0,1,4,2,3,5);w=a['weight']
    mean=(world*w[:,None,:,None,None,None]).sum(2)
    restored=world+(pred-mean)[:,:,None]
    potential=world[:,:,:,0,:16,:3]/A.SENSOR
    D2=np.log1p(.25*(potential[:,:,:,None]-potential[:,:,None,:])**2).mean((-1,-2))
    prob=w[:,None,None,:]*np.exp(-6.*D2)
    prob/=prob.sum(-1,keepdims=True)
    task=v.target_cost(restored[...,-10:,3],a['goal'][:,None,None,None])
    b=C.burden(pred)
    eligible=(b<=b[:,:,:1]+1.e-8).all(-1)
    command=np.where(eligible[:,:,None],prob@task,np.inf).argmin(-1)
    chosen=np.take_along_axis(restored,command[:,:,:,None,None,None],axis=3)[:,:,:,0]
    full=chosen.copy();full[...,-10:,3]-=a['goal'][:,None,None,None]
    risk=(w[:,None]*C.load_cost(full)).sum(-1)
    effort=(w[:,None,:,None]*C.burden(chosen)).sum(2)
    valid=(effort<=effort[:,:1]+1.e-8).all(-1)
    assert valid[:,0].all()
    options={'net':np.where(valid,risk,np.inf).argmin(1),'risk':risk.argmin(1),'info':rank['guard'],
             'wait':np.zeros(n,int)}
    return state,prior,options
@t.inference_mode()
def act(model,vis,packets):
    assert 'truth'not in vis and 'packets'not in vis
    state,prior,option=before(model,vis)
    initial=v.extend_state(state)
    dup=lambda x:np.repeat(x,2,0)
    row={}
    for name,first in option.items():
        ix=dup(first)
        events=dup(C.pick(vis['bank'],first))
        pulses=dup(C.pick(vis['pulses'],first));j=dup(vis['js'])
        measures=C.pick(packets,ix)
        cost=A.evidence(measures,events[:,0,:16],dup(vis['init']))
        x,o,w=A.log_tape(pulses,measures,events[:,0,:16],j,cost)
        suffix=A.features(dup(vis['plans']),events[:,:,16:],w[:,-1,None,None],j)
        pred=v.posterior_action(model,initial,(x,o,suffix),True)
        row[name+'_pulse']=ix
        row[name+'_pick']=v.optimize(pred,dup(vis['goal']),True)
        if name=='net':
            old=dup(C.pick(prior,first))
            same=v.posterior_action(model,initial,(old[:,0,:16],None,old[:,:,16:]),False)
            row['mask_pulse']=ix
            row['mask_pick']=v.optimize(same,dup(vis['goal']),True)
            np.testing.assert_array_equal(row['mask_pick'][::2],row['mask_pick'][1::2])
    return row
def summarize(choices,y,goal):
    vals={}
    for k in ('net','mask','risk','wait','info'):
        p=choices[k+'_pulse'];c=choices[k+'_pick']
        z=C.pick(y,p)
        r=v.metric(z,c,goal.repeat(2))
        r.update(trigger=(p!=0).astype(float))
        vals[k]={a:C.paired(b)for a,b in r.items()}
    return vals
def one(tag):
    a=wd.get(tag);y=a.pop('truth');rx=a.pop('packets')
    allstats={};saved={}
    for model in ('physical','joint','gru'):
        samples=[]
        for seed in ([None]if model=='physical'else tr.SEEDS):
            net=None if seed is None else tr.load(q.spec(model,seed))
            parts=[]
            for i in range(0,512,64):
                parts.append(act(net,{k:z[i:i+64]for k,z in a.items()},rx[2*i:2*(i+64)]))
            choices={k:np.concatenate([z[k]for z in parts])for k in parts[0]}
            for k,z in choices.items():saved[model+'_'+str(seed)+'_'+k]=z
            samples.append(summarize(choices,y,a['goal']))
        pooled={k:{field:np.mean([r[k][field]for r in samples],0)for field in vals}for k,vals in samples[0].items()}
        paired={}
        for k in ('mask','wait','info','risk'):
            diff=pooled[k]['full']-pooled['net']['full']
            delta=(pooled['net']['burden']-pooled[k]['burden']).mean(0)
            paired[k]=dict(gain=diff.mean(),lower=diff.mean()-student.ppf(1-.025/8,511)*diff.std(ddof=1)/np.sqrt(512),
               worse=int((diff<-1e-6).sum()),burden=delta.tolist(),ok=bool((delta<=0).all()))
        stats={k:{a:b.mean(0).tolist()for a,b in r.items()}for k,r in pooled.items()}
        allstats[model]=dict(metrics=stats,comparisons=paired)
        print(tag,model,stats['net']['trigger'],paired['wait'],flush=True)
    f=D/'pred'/('weak_'+tag+'.npz')
    co.save(f,**saved)
    return dict(seed=wd.ROOTS[tag],n=512,source=co.sha(wd.file(tag)),record=co.sha(f),rows=allstats)
def run():
    co.verify();tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    out={k:one(k)for k in wd.ROOTS}
    tests=[r for e in out.values()for r in e['rows']['joint']['comparisons'].values()]
    assert len(tests)==8
    f=D/'reports'/'weak.json'
    co.write(f,dict(source=source(),roots=out,tests=8,positive=sum(int(v['lower']>0)for v in tests),
       positive_with_effort=sum(int(v['lower']>0 and v['ok'])for v in tests),hardware=False))
    co.write(D/'state'/'weak.json',dict(source=source(),sha=co.sha(f)))
if __name__=='__main__':
    with (D/'state'/'weak.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
