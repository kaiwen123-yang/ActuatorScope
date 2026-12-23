"""C. Prospective rankings, budgeted comparisons, and validation-locked single-query policy."""
import numpy as np
from scipy.special import expit,log_expit
from scipy.stats import beta,t
UNIT=np.array([8.,.32,.20,.23,.14])
RATES=(1,5,10,20)
RULES=('learn','wave','mean','prob')
def signal(y):
    # Predict and measure in the same physical coordinates.
    q=y[...,3].astype(float)*1000;i=y[...,5].astype(float);s=y[...,4].astype(float)
    rms=lambda a:np.sqrt(np.mean(a*a,-1))
    v=np.stack((rms(q),abs(i).max(-1),rms(i),abs(s).max(-1),rms(s)),-1)
    z=v-v[...,:1,:]
    z[...,0]*=-1
    return z
def scores(y,risks,commands,rule):
    """Only prospective tensors. First 8/4 candidates may be sliced before this call."""
    if rule=='wave':
        x=signal(y)/UNIT
        quality=.02*np.tanh(x[...,0])-x[...,1:].max(-1)
    elif rule=='mean':quality=risks[...,0].astype(float)
    else:
        assert rule in ('prob','learn')
        r=risks.astype(float)
        quality=log_expit(r[...,11])-log_expit(r[...,10])
        if rule=='learn':
            quality+=.5*np.log(.1+np.logaddexp(0.,r[...,0]-.5*r[...,5]))
            quality-=.5*np.maximum(0.,(r[...,1:5]+r[...,6:10]).max(-1))
    different=abs(commands-commands[:,:1]).max(-1)>1.e-7
    quality=np.where(different,quality,-np.inf)
    idx=quality.argmax(1)
    chosen=quality[np.arange(len(idx)),idx]
    assert np.isfinite(chosen).all() and np.all(idx>0)
    return idx,chosen
def select(idx,score,rate):
    assert 0<rate<=100
    k=int(np.ceil(len(idx)*rate/100))
    order=np.argsort(-score,kind='stable')
    actions=np.zeros(len(idx),int);actions[order[:k]]=idx[order[:k]]
    return actions
def raw_guard(y):
    cost=signal(y)
    return np.where((cost[:,:,1:]<=1.e-8).all(-1),cost[:,:,0],-np.inf).argmax(1)
def paired(a):return (a[::2]+a[1::2])*.5
def outcome(deltas,actions):
    x=deltas[np.arange(len(actions)),actions]
    changed=actions!=0
    violated=(x[:,1:]>1.e-7).any(-1)
    allowed=(deltas[:,:,1:]<=1.e-7).all(-1)
    best=np.where(allowed,deltas[:,:,0],-np.inf).max(1)
    affected=changed.reshape(-1,2).any(1)
    bad=violated.reshape(-1,2).any(1)
    return dict(change=changed.astype(float),bad=violated.astype(float),gain=x[:,0],burden=x[:,1:],
          harm=(x[:,0]<-1.e-7).astype(float),good=((x[:,0]>.01)&~violated).astype(float),
          feasible=(best>.01).astype(float),admissible=allowed[:,1:].any(1).astype(float),
          oracle=best,affected=affected,breach=bad)
def upper(k,n,alpha):
    return float(beta.ppf(1.-alpha,k+1,n-k))if n>0 and k<n else 1.
def summarize(z,alpha=.025/3):
    n=int(z['affected'].sum());k=int(z['breach'].sum())
    g=paired(z['gain'])
    u=upper(k,n,alpha)
    lower=float(g.mean()+t.ppf(alpha,len(g)-1)*g.std(ddof=1)/np.sqrt(len(g)))
    y={key:z[key].mean(0).tolist()for key in ('change','bad','gain','burden','harm','good','oracle','feasible','admissible')}
    y.update(n=len(g),changed_parents=n,bad_parents=k,upper=u,lower=lower,
        risk_if_changed=float(z['bad'].sum()/z['change'].sum())if z['change'].sum()>0 else None,
        max_excess=z['burden'].max(0).tolist(),worst_gain=float(z['gain'].min()),
        excess95=np.percentile(z['burden'],95,axis=0).tolist())
    y['pass_check']=bool(y['change']>=.10 and u<=.05 and lower>0 and max(y['burden'])<=1.e-8)
    return y
def lock(y,pred,risk,commands,rule='learn'):
    idx,score=scores(pred,risk,commands,rule)
    delta=signal(y)
    order=np.argsort(-score,kind='stable')
    trials=[];best=None
    for rate in range(1,81):
        at=int(np.ceil(len(idx)*rate/100))-1
        bound=float(score[order[at]])
        a=np.where(score>=bound,idx,0)
        z=outcome(delta,a);n=int(z['affected'].sum());k=int(z['breach'].sum())
        gain=float(z['gain'].mean())
        ok=bool(n>=100 and upper(k,n,.025)<=.05 and gain>0 and z['burden'].mean(0).max()<=1e-8)
        trials.append(dict(rate=rate,threshold=bound,parents=n,violations=k,gain=gain,accepted=ok))
        if ok and (best is None or best['gain']<gain):best=trials[-1]
    return dict(chosen=best,trials=trials)
def apply(idx,score,lock):
    best=lock['chosen']
    if best is None:return np.zeros(len(idx),int)
    return np.where(score>=best['threshold'],idx,0)
def eval_row(y,pred,risk,cmd,lock_data,all_rules=True):
    delta=signal(y)
    actions={'guard':raw_guard(pred),'open':signal(pred)[:,:,0].argmax(1)}
    for rule in RULES if all_rules else ('wave',):
        idx,score=scores(pred,risk,cmd,rule)
        for rate in RATES:
            actions[f'{rule}{rate}']=select(idx,score,rate)
        if rule=='learn'and lock_data is not None:actions['locked']=apply(idx,score,lock_data)
    return {name:outcome(delta,a)for name,a in actions.items()},actions
def reduce(rows):
    report={};paired_stats={}
    for name in rows[0]:
        z=[r[name]for r in rows]
        values=[summarize(row)for row in z]
        avg={k:np.mean([v[k]for v in values],0).tolist()for k in ('change','bad','gain','burden','harm','good','admissible','feasible','oracle','excess95')}
        avg['risk_if_changed']=avg['bad']/avg['change']if avg['change']>0 else None
        avg['all_seeds_check']=bool(all(r['pass_check']for r in values))
        report[name]=avg
        if name=='locked':report[name]['seeds']=values
        if name in ('learn10','wave10','locked','guard'):
            for field in ('bad','gain','change','burden'):
                paired_stats[name+'_'+field]=np.mean([paired(r[field])for r in z],0)
    return report,paired_stats
