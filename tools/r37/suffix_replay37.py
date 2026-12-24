"""Post-execution causal decomposition. No results return to the online controller."""
import sys
import numpy as np
from base37 import D,SCALE,get,write,load,save,sha,metrics,pair,sign
import plant37 as plant
import task37 as task
import cost37 as costs
import joint_loop37 as run

T=task.TOTAL
ROOT=run.ROOT/'replay'
EPS=1.e-7


def dev(sense,ref,prev,residual):
    # Mirror the deployed float32 dev controller while integrating in double precision.
    q,v=sense.astype('f')[...,:2].transpose(2,0,1)
    req=ref+np.float32(.15)*(ref-q)-np.float32(.004)*v+residual
    low=np.maximum(prev-np.float32(.047),np.float32(-.15))
    high=np.minimum(prev+np.float32(.047),np.float32(.15))
    return np.maximum(low,np.minimum(high,req))


def branches(tag,record,idx):
    """P_0,...,P_T, U_0,...,U_{T-1}, in that order. The prefixes are actual commands."""
    data=task.public(tag)
    hidden=task.files(tag)[1]
    assert sha(hidden)==get(task.ROOT/f'{tag}.json')['truth']
    h=load(hidden,'z','x','noise','past')
    n=len(record['trace'])
    k=2*T+1
    tile=lambda x:np.repeat(x[idx,None],k,axis=1)
    param=tile(h['z']).reshape(k*n,-1)
    state=tile(h['x']).reshape(k*n,-1)
    prev=tile(data['cmd'][:,-1]).astype('d')
    sensor=tile(data['packet'][:,-1])
    ref=data['ref'][idx,:T].astype('f')
    plans=record['policy']
    assert plans.shape==(n,T,T)
    assert np.array_equal(plans,np.triu(plans))
    prefix=np.r_[np.arange(T+1),np.arange(T)]
    sequence=[]
    for j in range(T):
        residual=np.zeros((n,k),'f')
        residual[:,1:T+1]=plans[:,:,j]
        sent=dev(sensor,ref[:,j:j+1],prev.astype('f'),residual)
        np.testing.assert_allclose(sent[:,j+1],record['trace'][:,j,0],rtol=0.,atol=1.e-7)
        # Prefixes of P and U must coincide on the actual trajectory.
        ix=prefix>j
        sent[:,ix]=record['trace'][:,j:j+1,0]
        state,y,burden=plant.propagate(param,sent.reshape(n*k,1),state,prev.reshape(-1),160+j,4,True)
        y=y[:,0].reshape(n,k,-1)
        sensor=plant.receive(y,h['noise'][idx,None,j])
        trace=np.concatenate((sent[...,None],y[...,:6],burden[:,0].reshape(n,k,-1)),-1)
        np.testing.assert_array_equal(trace[:,j+1:T+1],np.broadcast_to(record['trace'][:,j:j+1],trace[:,j+1:T+1].shape))
        sequence.append(trace)
        prev=sent.astype('d')
    all_paths=np.stack(sequence,2)
    np.testing.assert_array_equal(all_paths[:,0],all_paths[:,T+1])
    np.testing.assert_array_equal(all_paths[:,T],record['trace'])
    return all_paths,ref.astype('d'),h['past'][idx]


def suffix_costs(x,ref):
    v=metrics(x[...,4:7],ref[:,None])
    dense=x[...,7:]
    return np.concatenate([v,np.stack([dense[...,0].max(-1),np.sqrt(dense[...,1].mean(-1)),
                            dense[...,2].max(-1),np.sqrt(dense[...,3].mean(-1))],-1)],-1)


def decompose(record,x,ref,past,retain):
    n,k=x.shape[:2]
    costs_all=costs.costs(x.reshape(-1,T,13),np.repeat(ref,k,0),
                          np.repeat(past,k,0)).reshape(n,k,-1)
    p=costs_all[:,:T+1]
    u=costs_all[:,T+1:]
    total=p[:,0]-p[:,-1]
    actual=p[:,:-1]-p[:,1:]
    drop=p[:,:-1]-u
    proposed=u-p[:,1:]
    np.testing.assert_allclose(drop+proposed,actual,atol=2e-11,rtol=0.)
    np.testing.assert_allclose(actual.sum(1),total,atol=2e-11,rtol=0.)
    # Check each action on the *same remaining* interval used for the comparison.
    updates=[]
    for j in range(T):
        old=j if retain else T+1+j
        future=suffix_costs(x[:,[old,j+1],j:],ref[:,j:])
        updates.append(future[:,0]-future[:,1])
    true=np.stack(updates,1)
    predicted=record['predicted'][:,:,:5].copy()
    predicted[:,:,1:]*=-1
    edits=record['decision'][:,:,2]!=(1 if retain else 0)
    change=(abs(record['trace'][:,:,0]-record['decision'][:,:,1])>EPS)
    # Distinguish changing the policy from changing the transmitted first command.
    prior=np.arange(T) if retain else np.arange(T)+T+1
    delayed=(abs(x[:,prior,np.arange(T),0]-record['trace'][:,:,0])<=EPS)
    altered=(np.max(abs(np.take(x[...,0],prior,axis=1)-x[:,1:T+1,:,0]),2)>EPS)
    physical=altered & delayed
    limits=true[:,:,1:] < -EPS
    sample=limits[:,:,:4].any(-1)
    dense=limits[:,:,4:].any(-1)
    before=x[:,:T]
    subsequent=x[:,1:T+1]
    switched=np.max(abs(before[:,:,:,0]-subsequent[:,:,:,0]),2)>EPS
    stats=dict(edit=edits,altered=altered,early=altered&~delayed,late=physical,
        switched=switched,switched_later=switched&(abs(before[:,np.arange(T),np.arange(T),0]-record['trace'][:,:,0])<=EPS),
        changed_vs_dev=change,negative_q=altered&(true[:,:,0]<-EPS),sample=altered&sample,
        dense=altered&dense,wrong=altered&((true[:,:,0]<-EPS)|sample|dense),
        model_error=np.abs(predicted[:,:,0]-true[:,:,0]),
        mean_accepted=predicted[:,:,0],mean_actual=true[:,:,0],bad_replan=actual[:,:,0]<-EPS,
        old_harm=drop[:,:,0]<-EPS,does_not_recover=(actual[:,:,0]<-EPS)&(proposed[:,:,0]>EPS),
        wrong_cost=altered*(np.maximum(0.,-true[:,:,0])))
    result=dict(actual=pair(actual),drop=pair(drop),proposed=pair(proposed),total=pair(total),
            remaining=pair(true),model=pair(predicted),**{key:pair(value.astype('d'))for key,value in stats.items()})
    return result


def evaluate(name,seed,rule,tag):
    f=run.raw_path(name,seed,rule,tag)
    other=run.scores_path(name,seed,rule,tag)
    stamp=get(other.with_suffix('.json'))
    assert stamp['trajectory']==sha(f) and stamp['score']==sha(other)
    assert stamp['data']==get(task.ROOT/f'{tag}.json')
    r=load(f)
    x,ref,past=branches(tag,r,slice(None))
    baseline=costs.reader(tag,'anchor',0,'dev')
    np.testing.assert_array_equal(x[:,0],baseline['trace'])
    z=decompose(r,x,ref,past,rule.startswith('retain'))
    np.testing.assert_allclose(z['total'],load(other,'delta')['delta'],atol=2.e-11,rtol=0.)
    assert all(np.isfinite(a).all()for a in z.values())
    file=ROOT/f.name
    save(file,**z)
    print(name,seed,rule,tag,'verified',len(z['total']),flush=True)
    return dict(sha=sha(file),score=sha(other),trajectory=sha(f),control=sha(other.with_suffix('.json')))


def check():
    f=run.ROOT/'pilot.npz'
    assert get(run.ROOT/'pilot.json')['full']['sha']==sha(f)
    r=load(f)
    x,ref,past=branches('pilot',r,slice(0,32))
    z=decompose(r,x,ref,past,True)
    first=costs.sim.execute('pilot','anchor',None,'dev',slice(0,32),task.public('pilot'))
    np.testing.assert_array_equal(x[:,0],first['trace'])
    print('pilot',x.shape,flush=True)
    write(ROOT/'pilot.json',dict(histories=len(x),branches=x.shape[1],ticks=x.shape[2],
           max_error=float(abs((z['drop']+z['proposed']).sum(1)-z['total']).max()),
           baseline_identical=True,issued_identical=True,source=sign(__file__,plant.__file__)))


if __name__=='__main__':
    if sys.argv[1]=='check':
        check()
    else:
        name,seed,rule=sys.argv[1:4]
        rows={tag:evaluate(name,int(seed),rule,tag)for tag in sys.argv[4:]}
        write(ROOT/f'{name}_{seed}_{rule}.json',dict(data=rows,source=sign(__file__,plant.__file__)))
