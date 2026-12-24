"""Matched policy-suffix and short-lookahead comparisons with actual simulated feedback."""
import sys
import time
import torch as t
import numpy as np

from base37 import D,SEEDS,SCALE,get,sha,write,save,load,sign
import laws37 as laws
import feedback37 as fb
import bank37 as bank
import task37 as task
import control37 as ctrl
import cost37 as costs
import joint37 as joint
import mpc37 as mpc

ROOT=D/'joint'
T=task.TOTAL


def raw_path(name,seed,rule,tag):
    return ROOT/'episodes'/f'{name}_{seed}_{rule}_{tag}.npz'


def scores_path(name,seed,rule,tag):
    return ROOT/'scores'/f'{name}_{seed}_{rule}_{tag}.npz'


def signature(name,seed):
    sources=sign(__file__,joint.__file__,mpc.__file__,costs.__file__,fb.__file__,task.__file__,
              joint.interval.__file__,joint.query.__file__,joint.query.cad.__file__,
              joint.query.first.__file__,joint.query.motor.__file__,bank.__file__,laws.__file__)
    tr=joint.query.tr
    if name=='equal':
        sources['weight']=sha(D.parent/'p1t'/'models'/f'equal_28_{seed}.pt')
    elif name!='cloud':
        net='gru37' if name=='gru37' else 'port'
        sources['weight']=sha(tr.LOGS/(tr.key(net,seed)+'.pt'))
        if name in joint.query.NAMES:
            sources['correction']=sha(joint.fit.model_path(name,seed))
    return sources


@t.inference_mode()
def episode(tag,name,net,rule,data,idx,steps=T):
    obj=task.Object(tag,idx)
    ref=bank.tensor(data['ref'][idx])
    prev=data['cmd'][idx,-1].astype('d')
    packet=data['packet'][idx,-1]
    n=len(prev)
    stored=ref.new_zeros(n,T)
    start=time.perf_counter()
    obs=joint.observe(name,net,data,idx)
    trace=[]; plans=[]; diagnostics=[]; decisions=[]; times=[]
    for j in range(steps):
        if rule=='shape':
            a=mpc.plan(obs,ref[:,j:j+10])
            aux=ref.new_zeros(n,15)
        else:
            a,schedule,aux=joint.plan(obs,ref[:,j:T],rule,stored)
            plans.append(t.nn.functional.pad(schedule,(j,0)).cpu().numpy())
            stored=schedule[:,1:]
        z=a.cpu().numpy()
        assert np.isfinite(z).all() and z[:,7].max()<1.e-6
        command=z[:,0].astype('d')
        check,_=laws.reference_action(laws.CONTINUE,packet,data['ref'][idx,j],0.,prev)
        np.testing.assert_allclose(z[:,1],check,atol=1.e-6,rtol=0.)
        if rule!='shape':
            held,_=laws.reference_action(laws.CONTINUE,packet,data['ref'][idx,j],0.,prev,
                                            plans[-1][:,j])
            np.testing.assert_allclose(command,held,atol=1.e-6,rtol=0.)
        assert abs(command-prev).max()<=laws.CONTINUE.slew+1.e-6 and abs(command).max()<=.150001
        decisions.append(z)
        diagnostics.append(aux.cpu().numpy())
        times.append(time.perf_counter()-start)
        packet,truth,integrals=obj.step(command,prev)
        trace.append(np.column_stack([command,truth[:,:6],integrals]))
        prev=command
        if j+1!=steps:
            start=time.perf_counter()
            obs.read(command,packet)
    result=dict(trace=np.stack(trace,1),decision=np.stack(decisions,1),
                predicted=np.stack(diagnostics,1),seconds=np.array(times))
    if rule!='shape':
        result['policy']=np.stack(plans,1)
    return result


def score(tag,record):
    dev=costs.reader(tag,'anchor',0,'dev')
    ref=load(task.files(tag)[0],'ref')['ref'][:,:T].astype('d')
    past=load(task.files(tag)[1],'past')['past']
    data=costs.compare(record,dev,ref,past)
    if 'policy' in record:
        sel=record['decision'][...,2]
        d=record['policy']
        before=np.concatenate([np.zeros_like(d[:,:1]),d[:,:-1]],1)
        before=np.triu(before)
        suffix_changed=(abs(d-before).max(-1)>1.e-7)
        data['used_incumbent']=costs.pair((sel==1).mean(-1))
        data['policy_change']=costs.pair(suffix_changed.mean(-1))
        data['plan_without_edit']=costs.pair((suffix_changed&(abs(d-before).diagonal(axis1=1,axis2=2)<=1.e-7)).mean(-1))
    assert data['first_hist'].sum()==len(ref)
    assert all(np.isfinite(v).all()for v in data.values())
    return data


def run(name,seed,rule,tags):
    network=joint.model(name,seed)
    source=signature(name,seed)
    for tag in tags:
        f=raw_path(name,seed,rule,tag)
        scores=scores_path(name,seed,rule,tag)
        meta=scores.with_suffix('.json')
        desc=get(task.ROOT/f'{tag}.json')
        if meta.exists():
            info=get(meta)
            assert (info['source'],info['trajectory'],info['score'],info['data'])==(source,sha(f),sha(scores),desc)
            continue
        data=task.public(tag)
        n=len(data['cmd'])
        start=time.perf_counter()
        out=episode(tag,name,network,rule,data,slice(0,n))
        if tag=='shock':
            np.testing.assert_allclose(out['trace'][::2,0,0],out['trace'][1::2,0,0],atol=1.e-6)
        save(f,**out)
        z=score(tag,out)
        save(scores,**z)
        write(meta,dict(source=source,trajectory=sha(f),data=desc,score=sha(scores),n=n,
                          seconds=time.perf_counter()-start))
        print(tag,name,seed,rule,n,round(time.perf_counter()-start,2),flush=True)


@t.inference_mode()
def check():
    data=task.public('pilot')
    ix=slice(0,32)
    ref=bank.tensor(data['ref'][ix,:T])
    original=joint.model('port',6101)
    control=joint.observe('port',original,data,ix)
    refit=joint.observe('normal',joint.model('normal',6101),data,ix)
    proposals=joint.proposals(mpc.base_action(control,ref),ref,t.zeros_like(ref))
    first,w=control.preview(ref,proposals)
    other,v=refit.preview(ref,proposals)
    t.testing.assert_close(w,v[:,8:],rtol=1.e-4,atol=1.e-5)
    t.testing.assert_close(first[:,:,:,0,0],other[:,:,8:,0,0],rtol=0.,atol=1.e-6)
    report={'reference_first':float((first[:,:,:,0,0]-other[:,:,8:,0,0]).abs().max()),
            'reference_max_mrad':1000*float((first[...,4]-other[:,:,8:,:,4]).abs().max())}
    for name,seed in [('cloud',0),('equal',5011),('gru37',6101),('port',6101),('full',6101)]:
        net=joint.model(name,seed)
        test=joint.observe(name,net,data,ix)
        schedules=[]
        for rule in joint.RULES:
            p,s,y=joint.plan(test,ref,rule,t.zeros_like(ref))
            schedules.append(s)
            assert p[:,7].abs().max()<1.e-6
        for j in (0,2):
            t.testing.assert_close(schedules[j],schedules[j+1],rtol=0.,atol=1.e-6)
        # No branch from a hypothetical rollout has entered the history.
        again=joint.plan(test,ref,'restart',t.zeros_like(ref))[1]
        t.testing.assert_close(again,schedules[0],rtol=0.,atol=0.)
        steps=T if name=='full' else 3
        out=episode('pilot',name,net,'retain_dense',data,ix,steps)
        report[name]=dict(steps=steps,seconds=float(out['seconds'].sum()),histories=32)
        if steps==T:
            save(ROOT/'pilot.npz',**out)
            report[name]['sha']=sha(ROOT/'pilot.npz')
        print(name,report[name],flush=True)
    write(ROOT/'pilot.json',report)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='check':
        check()
    else:
        run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
