"""P1U: single-history decisions, phase-coupled oracle and fixed coverage comparisons."""
import os,sys,fcntl,json,time,subprocess as sp
import numpy as np
from scipy.stats import t
from scipy.special import expit
import p1u_predict as p
from p1u_predict import data,tr,co,D,read,clock,dense,net,ROOTS
import p1s_risk as C
import p1s_score as old
R=D/'reports'
ALL=(*p.LEGACY,*net.MODES)
CORE=('phase','gru','point','separate')
def source():return [co.sha(__file__),*old.sign(),*p.source()]
def members(mode):return [s for s in p.specs()if s[0]==mode]
def signed(mode):return D/'score'/(mode+'.json')
def file(mode,k):return D/'score'/(mode+'_'+k+'.npz')
def validate(mode):
    a=read(signed(mode))
    assert a['source']==source()and a['method']==mode and a['receipts']==[co.sha(p.receipt(s))for s in members(mode)]
    assert set(a['rows'])==set(ROOTS[1:])
    for k,x in a['rows'].items():
        assert x['sha']==co.sha(file(mode,k))and x['label']==co.sha(data.file(k))
    return a
def select(s,k,v,cmd,locks):
    key=p.best_key(s)
    comparisons=p.scores(v,cmd)
    policies=p.apply(comparisons,locks)
    result={name:policies[key+'_'+str(level)]for name,level in (('main',1),('rank4',4),('rank20',20))}
    for name in comparisons:result['rule_'+name]=policies[name+'_1']
    for name in (key,'previous','event'):
        matrix=comparisons[name]
        idx=matrix.argmax(-1);score=matrix.max(-1)
        stride=2 if k=='unseen'else 1
        changed=C.select(idx[::stride],score[::stride],10).repeat(stride)
        result['top10'if name==key else name+'10']=changed.astype('i1')
    if k=='unseen':
        for item in result.values():np.testing.assert_array_equal(item[::2],item[1::2])
    return result
def report(z,v):
    n=len(v);ix=np.arange(n)
    change=v!=0
    chosen=z['robust'][ix,v]
    gain=chosen[:,0]
    risks=chosen[:,1:]
    breach=(risks>1.e-7).any(-1)
    fail=change&(breach|(gain<=.01))
    primary=C.paired(gain)
    record=change.reshape(-1,2).any(1)
    affects=int(record.sum())
    bad=int(breach.reshape(-1,2).any(1).sum())
    failures=int(fail.reshape(-1,2).any(1).sum())
    mn=primary.mean()
    lower=mn-t.isf(.025/3,len(primary)-1)*primary.std(ddof=1)/np.sqrt(len(primary))
    affected=max(1,change.sum())
    y=dict(n=n//2,histories=n,changed=int(change.sum()),coverage=float(change.mean()),selected_parents=affects,
       breach_count=int(breach.sum()),breach_rate=float(breach.mean()),breach_parents=bad,
       among_changed=float(breach.sum()/affected)if change.any()else None,
       upper=C.upper(bad,affects,.025/3),failed_parents=failures,bad_or_no_gain=int(fail.sum()),
       lower=float(lower),worst=float(gain.min()),minimum_gain=float(mn),
       harm=int((gain< -1.e-7).sum()),burden=risks.mean(0).tolist(),excess=risks.max(0).tolist(),
       action=np.bincount(v,minlength=8).tolist(),
       passed=bool(bad==0 and change.mean()>=.1 and lower>0))
    for name in ('sampled','dense','factual','dense_factual'):
        a=z[name][ix,v]
        y[name]=dict(gain=float(a[:,0].mean()),breaches=int((a[:,1:]>1e-7).any(-1).sum()))
    return y,dict(gain=primary,bad=C.paired(breach.astype(float)),fail=C.paired(fail.astype(float)),choice=v)
def targets(gold):
    sample=clock.effect(gold['w']);dense_delta=dense.difference(gold['dense'])
    index=np.arange(len(sample));phase=gold['origin']
    values=dict(sampled=p.collapse(sample),dense=p.collapse(dense_delta),
          robust=p.collapse(np.concatenate((sample,dense_delta),axis=1)),factual=sample[index,phase],
          dense_factual=dense_delta[index,phase])
    np.testing.assert_allclose(values['factual'],C.signal(gold['truth']),atol=1e-9,rtol=1.e-10)
    return values
def motion(k,y,truth):
    x=y[:,:4,:,3].astype('d')-truth[:,:4,:,3]
    delta=1000.*(x[:,1:]-x[:,:1])
    rms=lambda a:np.linalg.norm(a.reshape(len(a),30),axis=1)/np.sqrt(30.)
    e=rms(delta)
    if k.startswith(('rest','sticky')):return rms(delta[1::2]-delta[::2])
    if k in ('check','normal','heavy','far','exact','unseen'):return C.paired(e)
    return e[1::2]
def compute(mode,k):
    # Predictions, prospective scores and actions are collected before using this group's outcomes.
    planned=data.observations(k)['plans'][:,2]
    sets=[]
    for s in members(mode):
        r=p.forecast(s,k)
        policies=select(s,k,r,planned,read(p.locked(s))['thresholds'])
        sets.append((r,policies))
    gold=data.read(k)
    z=targets(gold)
    outcome=z['robust']
    allowed=(outcome[...,1:]<=1.e-7).all(-1)&(outcome[...,0]>.01)
    best=np.where(allowed,outcome[...,0],0.).max(-1)
    mot=[];err=[];options={};samples={}
    for v,policies in sets:
        mot.append(motion(k,v['y'],gold['truth']))
        if 'wave'in v:
            diff=abs(v['wave'].astype(float)-gold['w'])
            mask=gold['valid']
            yprob=v['probability']
            err.append(dict(wave_mae=diff[mask].mean((0,1,2)).tolist(),
               interval_brier=float(np.mean((yprob-mask)**2)),
               omitted=float(((yprob<.5)&mask).sum()/mask.sum()),
               dense_mae=abs(v['dense']-gold['dense'][...,:5])[mask].mean((0,1)).tolist(),
               useful_brier=float(((expit(v['envelope'][:,1:,5])-allowed[:,1:])**2).mean())))
        for name,idx in policies.items():
            result,paired=report(z,idx)
            options.setdefault(name,[]).append(result)
            if name in ('main','top10','rule_previous','rule_event'):
                for field,val in paired.items():samples.setdefault(name+'_'+field,[]).append(val)
    policies={}
    for name,results in options.items():
        keys=('coverage','breach_count','breach_parents','failed_parents','breach_rate','minimum_gain','harm','burden')
        a={key:np.mean([r[key]for r in results],0).tolist()for key in keys}
        a.update(all_pass=all(r['passed']for r in results),individual=results if name in ('main','top10')else [])
        policies[name]=a
    scores={name:np.stack(x)if name.endswith('_choice')else np.mean(x,0)for name,x in samples.items()}
    scores['motion']=np.mean(mot,0)
    co.save(file(mode,k),**scores)
    return dict(sha=co.sha(file(mode,k)),n=len(best)//2,label=co.sha(data.file(k)),
       available=int((best>0).sum()),privileged_best=float(best.mean()),motion=float(scores['motion'].mean()),
       individual_motion=np.mean(mot,axis=1).tolist(),policies=policies,diagnostic=err)
def one(mode):
    if signed(mode).exists():validate(mode);return
    for s in members(mode):p.certify(s)
    results={k:compute(mode,k)for k in ROOTS[1:]}
    co.write(signed(mode),dict(method=mode,source=source(),receipts=[co.sha(p.receipt(s))for s in members(mode)],rows=results))
    print('SCORED',mode,results['check']['policies']['main']['all_pass'],time.strftime('%T'),flush=True)
def compare():
    refs={k:validate(k)['rows']for k in ALL}
    grouped={};report={}
    # Five competing methods, motion and two decision criteria at both the deployed and matched rate.
    count=len(ROOTS[1:])*(len(ALL)-1)*5
    for k in ROOTS[1:]:
        store={}
        for name in ALL:
            with np.load(file(name,k),allow_pickle=False)as box:store[name]={key:box[key]for key in box.files}
        for name in ALL:
            if name=='phase':continue
            for field,direction in [('motion',-1.),('main_bad',-1.),('main_gain',1.),('top10_bad',-1.),('top10_gain',1.)]:
                diff=direction*(store['phase'][field]-store[name][field])
                grouped.setdefault(name,{}).setdefault(field,{})[k]=old.diff(diff,count)
    for name,rows in refs.items():
        record=[k for k,v in rows.items()if v['policies']['main']['all_pass']]
        report[name]=dict(check=rows['check']['policies']['main'],pass_groups=record)
    return dict(comparisons=grouped,diagnostic_count=count,goals=report)
def main(follow):
    co.verify()
    with (D/'state'/'scores.lock').open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo=list(ALL)
        while todo:
            ready=[name for name in todo if all(p.receipt(s).exists()for s in members(name))]
            if not ready:
                if not follow or (sp.run(['tmux','has-session','-t','=as-p1uforecast'],capture_output=True).returncode and not all(p.receipt(s).exists()for k in todo for s in members(k))):raise RuntimeError(todo)
                time.sleep(18);continue
            for k in ready:one(k);todo.remove(k)
        result=compare()
        co.write(R/'primary.json',dict(source=source(),results=result,inputs={k:co.sha(signed(k))for k in ALL}))
        co.write(D/'state'/'scored.json',dict(source=source(),main=co.sha(R/'primary.json')))
        print('DONE',result['diagnostic_count'],result['goals']['phase']['pass_groups'],flush=True)
if __name__=='__main__':main('follow'in sys.argv)
