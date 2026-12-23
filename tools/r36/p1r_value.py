"""Supplement: a control-conditioned information score before a nonzero movement, then actual posterior and choice."""
import sys,time,json,fcntl
from pathlib import Path
import numpy as np,torch as t
from scipy.stats import t as student
import p1r_opportunity as exp
from p1r_score import A,C,d,q,tr,co,D,SCALE
from p1r_probe import convert,suffix as posterior_action
REG=co.TOP/'experiments/r36/p1r_value.md'
def sign():return [co.sha(__file__),co.sha(REG),*exp.signature(),*q.sig(),co.sha(C.__file__),co.sha(Path(__file__).with_name('p1r_probe.py'))]
def target_cost(q,goal):
    return np.sqrt(((q-goal[...,None])**2).mean(-1))*1000.
def prior_rank(bank,pred,weight,goal):
    # One estimate per world, identical learned deviation for all explanations of the same prefix.
    world=bank.transpose(0,1,4,2,3,5)
    nominal=(world*weight[:,None,:,None,None,None]).sum(2)
    sim=world+(pred-nominal)[:,:,None]
    score=target_cost(sim[...,-10:,3],goal[:,None,None,None])
    obs=world[:,:,:,0,:16,:3]/A.SENSOR
    dist=np.log1p(.25*(obs[:,:,:,None]-obs[:,:,None,:])**2).mean((-1,-2))
    belief=weight[:,None,None,:]*np.exp(-6.*dist)
    belief/=belief.sum(-1,keepdims=True)
    avg=(weight[:,None,:,None]*score).sum(2)
    informed=belief@score
    expected_move=(weight[:,None,:]*C.load_cost(sim[:,:,:,0,:16])).sum(-1)
    safe=C.burden(pred)
    allowed=(safe<=safe[:,:,:1]+1.e-8).all(-1)
    result={}
    for name,ok in [('open',np.ones_like(allowed)),('guard',allowed)]:
        decision=np.where(ok[:,:,None],informed,np.inf).argmin(-1)
        active=(weight[:,None,:]*np.take_along_axis(score,decision[...,None],axis=-1)[...,0]).sum(-1)
        without=np.where(ok,avg,np.inf).min(-1)
        utility=without-active-.10*expected_move
        result[name]=utility.argmax(-1)
    return result
def plan_array(a):
    n=len(a['x'])
    pulse=np.broadcast_to(a['pulses'][:,:,None,:],(n,5,4,16))
    task=np.broadcast_to(a['plans'][:,None],(n,5,4,10))
    return np.concatenate([pulse,task],3)
@t.inference_mode()
def choose_probe(model,a):
    assert 'packets'not in a and 'truth'not in a
    prior=A.features(plan_array(a),a['bank'],a['weight'][:,None,None,None],a['js'])
    if model is not None:
        state=model.scan(model.initial(convert(a['context'])),convert(a['x']),convert(a['obs']))[0]
        pred=model.forecast(state,convert(prior).flatten(1,2)).reshape(len(prior),5,4,26,6).cpu().numpy()*SCALE
    else:
        state=None;pred=prior[...,1:7]*SCALE
    return state,prior,prior_rank(a['bank'],pred,a['weight'],a['goal'])
def metric(y,action,goal):
    v=y.copy();v[:,:,-10:,3]-=goal[:,None,None]
    return C.outcome(v,action)
def optimize(pred,goal,guard):
    pred=pred.copy();pred[:,:,-10:,3]-=goal[:,None,None]
    return C.choose(pred,guard)
def extend_state(state):return None if state is None else tuple(v.repeat_interleave(2,dim=0)for v in state)
def run_policies(model,a,packets,offset):
    state,priors,rank=choose_probe(model,a)
    n=len(a['x'])
    rng=np.random.default_rng([398222,offset])
    methods={}
    for policy in ('wait','early','late'):
        first=0 if policy=='wait'else (1 if policy=='early'else 3)
        pulse=np.zeros(n,int)if first==0 else first+rng.integers(2,size=n)
        for g in ('open','guard'):methods[g,policy]=pulse
    for k,p in rank.items():methods[k,'active']=p
    result={}
    again=lambda x:x.repeat(2,axis=0)
    initial=extend_state(state)
    # Counterfactual outcomes are kept separate. One history per policy, no borrowing a report from another path.
    for (g,k),decision in methods.items():
        ix=again(decision)
        u=again(C.pick(a['pulses'],decision))
        world=again(C.pick(a['bank'],decision))
        events=world[:,0,:16]
        rx=C.pick(packets,ix)
        scores=A.evidence(rx,events,again(a['init']))
        x,o,weight=A.log_tape(u,rx,events,again(a['js']),scores)
        v=A.features(again(a['plans']),world[:,:,16:],weight[:,-1,None,None],again(a['js']))
        read=posterior_action(model,initial,(x,o,v),True)
        given=again(C.pick(priors,decision))
        blocked=posterior_action(model,initial,(given[:,0,:16],None,given[:,:,16:]),False)
        for extra,pred in [('',read),('_masked',blocked)]:
            action=optimize(pred,again(a['goal']),g=='guard')
            prefix=g+'_'+k+extra
            result[prefix+'_pulse']=ix
            result[prefix+'_command']=action
            if extra:np.testing.assert_array_equal(action[::2],action[1::2])
    return result
def summarize(table,truth,goal):
    out={};comparisons={};arrays={}
    for g in ('guard','open'):
        out[g]={}
        for key in ('wait','early','late','active'):
            for extra in ('','_masked'):
                tag=g+'_'+key+extra
                chosen=table[tag+'_pulse'];idx=table[tag+'_command']
                v=C.pick(truth,chosen)
                m=metric(v,idx,goal)
                m['trigger']=(chosen!=0).astype(float)
                m['early']=np.isin(chosen,[1,2]).astype(float)
                m['late']=np.isin(chosen,[3,4]).astype(float)
                m['different_action']=np.repeat((idx[::2]!=idx[1::2]).astype(float),2)
                out[g][key+extra]={name:C.paired(val)for name,val in m.items()}
    return out
def evaluate(tag):
    data=exp.read(tag)
    target=data.pop('truth');packets=data.pop('packets')
    stats={};saved={}
    methods=('physical','joint','gru','nopair')
    for name in methods:
        samples=[]
        for seed in ([None]if name=='physical'else tr.SEEDS):
            m=None if seed is None else tr.load(q.spec(name,seed))
            chunks=[]
            for offset in range(0,len(data['x']),64):
                a={k:v[offset:offset+64]for k,v in data.items()}
                chunks.append(run_policies(m,a,packets[2*offset:2*(offset+64)],offset))
            choices={k:np.concatenate([r[k]for r in chunks])for k in chunks[0]}
            for k,v in choices.items():saved[name+'_'+str(seed)+'_'+k]=v
            samples.append(summarize(choices,target,data['goal'].repeat(2)))
        results={};gains={}
        for g in ('guard','open'):
            pooled={k:{stat:np.mean([a[g][k][stat]for a in samples],0)for stat in item}
                    for k,item in samples[0][g].items()}
            results[g]={k:{stat:value.mean(0).tolist()for stat,value in item.items()}for k,item in pooled.items()}
            for other in ('active_masked','wait','early','late'):
                delta=pooled[other]['full']-pooled['active']['full']
                assert len(delta)==512
                burden=(pooled['active']['burden']-pooled[other]['burden']).mean(0)
                gains[g+'_'+other]=dict(gain=delta.mean(),lower=delta.mean()-student.ppf(1.-.025/8,511)*delta.std(ddof=1)/np.sqrt(512),
                        worse=int((delta<-1.e-6).sum()),delta=burden.tolist(),all_nonincreasing=bool((burden<=0).all()))
        stats[name]=dict(metrics=results,gains=gains)
        print('OPPORTUNITY',tag,name,results['guard']['active']['trigger'],gains['guard_wait'],flush=True)
    f=D/'pred'/('opportunity_'+tag+'.npz')
    co.save(f,**saved)
    return dict(n=512,source=co.sha(exp.file(tag)),records=co.sha(f),stats=stats)
def main():
    co.verify();tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    result={k:evaluate(k)for k in exp.ROOTS}
    tests=[v for x in result.values()for key,v in x['stats']['joint']['gains'].items()if key.startswith('guard_')]
    assert len(tests)==8
    out=D/'reports'/'value.json'
    co.write(out,dict(source=sign(),scope='synthetic equal-time P1, 26 ticks per option',hardware=False,roots=result,
        positive=sum(int(v['lower']>0)for v in tests),all_pass=all(v['lower']>0 and v['all_nonincreasing']for v in tests)))
    co.write(D/'state'/'value.json',dict(source=sign(),sha=co.sha(out)))
if __name__=='__main__':
    with (D/'state'/'value.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
