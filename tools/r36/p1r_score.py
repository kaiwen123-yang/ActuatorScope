"""Freeze autonomous forecasts. Use the final weights for all start times. No test-based optimization."""
from pathlib import Path
import numpy as np,torch as t
import sys,json,time,fcntl,subprocess as sp
from scipy.stats import t as student
import p1r_queue as q
import p1r_actions as C
import p1r_filter as A
import p1r_data as d
from p1r_queue import tr,co,D
from p1r_data import SCALE,TEST
def read(f):return json.loads(f.read_text())
def sign():return [co.sha(__file__),co.sha(C.__file__),*q.sig()]
def path(spec):return D/'pred'/(tr.key(spec)+'.npz')
def cert(spec):
    f=path(spec);r=read(f.with_suffix('.json'))
    assert r['code']==sign() and r['weight']==tr.receipt(spec)['sha']and r['sha']==co.sha(f)
    return r
def mode(spec):return spec[0]if spec[1]else spec[0]+'_small'
def key(tag,active=True):return tag+(''if active else '_fixed')
def views(spec):
    # In addition to matched evaluation, cross the two training and inference conditions.
    return (True,False)if mode(spec)in ('joint','fixed')else (True,)
def physical(tag):
    obs,b,u,rx,h,cost=A.view(tag)
    mass=A.posterior(cost)[:,A.OFFSETS]
    worlds=b['plan'].transpose(0,2,1,3,4,5)
    out={'fixedphys':worlds[:,:,0],
         'map':np.take_along_axis(worlds,mass.argmax(2)[:,:,None,None,None,None],axis=2)[:,:,0],
         'soft':np.sum(worlds*mass[:,:,:,None,None,None],2)}
    c,x,v,plans=A.get(tag,True,False)
    np.testing.assert_allclose(plans[...,1:7]*SCALE,out['soft'],atol=3.e-6)
    return out
@t.inference_mode()
def predict(spec):
    f=path(spec)
    if f.with_suffix('.json').exists():cert(spec);return
    m=tr.load(spec)
    rows={};checks={}
    for tag in TEST:
        for active in views(spec):
            batch=[t.from_numpy(x).cuda()for x in A.get(tag,active,False)]
            future=[];prior=[]
            for sub in zip(*(x.split(256)for x in batch)):
                y,z=m(*sub)
                assert t.isfinite(z).all()and t.isfinite(y).all()
                t.testing.assert_close(z[:,:,1,:2],z[:,:,3,:2],atol=.00012,rtol=.00012)
                future.append(z.cpu().numpy());prior.append(y.cpu().numpy())
            k=key(tag,active)
            rows[k]=np.concatenate(future)*SCALE
            rows['prior_'+k]=np.concatenate(prior)*SCALE
            if active and tag in ('up','rest60'):
                checks[k]=tr.checks(m,tuple(batch));m.eval()
    co.save(f,**rows)
    co.write(f.with_suffix('.json'),dict(code=sign(),sha=co.sha(f),weight=tr.receipt(spec)['sha'],checks=checks))
    print('PRED',tr.key(spec),flush=True)
def compare(other,candidate,num=38):
    v=other-candidate;n=len(v)
    assert v.shape==(1024,)and np.isfinite(v).all()
    return dict(gain=float(v.mean()),lower=float(v.mean()-student.ppf(1.-.025/num,n-1)*v.std(ddof=1)/np.sqrt(n)),
        n=n,worse=int((v<-1.e-6).sum()),worst=int(v.argmin()),max_loss=float(-v.min()))
def cases(tag):
    if tag in ('up','down'):return [('early','changed',1),('late','changed',2)]
    if tag.startswith('rest'):return [('preload','interaction',2)]
    return [('final','main',2)]
def predictions(tag):
    groups={k:[(v,None)]for k,v in physical(tag).items()}
    for spec in q.jobs():
        with np.load(path(spec),allow_pickle=False)as ar:
            for active in views(spec):
                k=key(tag,active)
                method=mode(spec)
                if method=='fixed':method='test_only'if active else 'fixed'
                elif not active:method='train_only'
                groups.setdefault(method,[]).append((ar[k],ar['prior_'+k]))
    return groups
def summarize(tag):
    y=d.load(tag,['truth','history'])
    truth=y['truth'].astype(float)
    stats={};arrays={};pairs={}
    for method,items in predictions(tag).items():
        values=[]
        for pred,prior in items:
            s=C.metrics(truth,pred)
            if prior is not None:
                err=prior.astype(float)-y['history'][:,48:]
                s['prior_packet']=C.paired(np.sqrt(np.mean((err[...,:3]/SCALE[:3])**2,axis=(1,2))))
                s['prior_load']=C.paired(1000*np.sqrt(np.mean(err[...,3]**2,1)))
            values.append(s)
        pooled={k:np.mean([z[k]for z in values],0)for k in values[0]}
        stats[method]={k:a.mean(0).tolist()for k,a in pooled.items()}
        stats[method]['seeds']=[z['main'].mean(0).tolist()for z in values]
        for case,metric,idx in cases(tag):
            v=pooled[metric][:,idx]
            arrays[method+'_'+case]=v
            stats[method]['tail_'+case]=float(np.sort(v)[-52:].mean())
            if metric=='interaction':arrays['zero_'+case]=pooled['zero'][:,idx]
        for k in ('guard_tracking','guard_gain','guard_exceeded','open_regret','interaction'):
            arrays[method+'_'+k]=pooled[k]
    if tag!='exact':
        for case,_,_ in cases(tag):
            for alt in ('fixedphys','map','soft','gru',*(['zero']if tag.startswith('rest')else [])):
                pairs[alt+'_'+case]=compare(arrays[alt+'_'+case],arrays['joint_'+case])
    f=D/'pred'/('paired_'+tag+'.npz')
    co.save(f,**arrays)
    return dict(n=len(truth)//2,seed=d.TAGS[tag][0],methods=stats,tests=pairs,sha=co.sha(f))
def report():
    r=read(D/'state'/'trained.json')
    assert r['source']==q.sig()
    runs={}
    for spec in q.jobs():
        c=cert(spec);train=tr.receipt(spec)
        assert r['models'][tr.key(spec)]==c['weight']
        runs[tr.key(spec)]={**train,'pred':c['sha'],'causal':c['checks']}
    results={tag:summarize(tag)for tag in TEST}
    tests=[v['lower']for a in results.values()for v in a['tests'].values()]
    assert len(tests)==38
    total=sum(v['steps']for v in runs.values())
    assert total==34816 and len(runs)==17
    a=results['exact']['methods']
    guard=a['joint']['main'][-1]<=a['fixedphys']['main'][-1]*1.05
    co.write(D/'reports'/'main.json',dict(scope='synthetic P1R only',hardware=False,sealed=False,
              source=sign(),roots=results,tests=38,passed=sum(v>0 for v in tests),protected=guard))
    co.write(D/'reports'/'runs.json',dict(source=sign(),models=runs,updates=total))
    co.write(D/'state'/'scored.json',dict(source=sign(),hashes={k:co.sha(D/'reports'/(k+'.json'))for k in ('main','runs')}))
    print('SCORED',len(runs),sum(v>0 for v in tests),guard,flush=True)
def wait_check():
    if (D/'state'/'trained.json').exists():return
    if all(sp.run(['tmux','has-session','-t',k],capture_output=True).returncode for k in ('as-p1rtrain','as-p1rrecover')) and not (D/'state'/'trained.json').exists():
        raise RuntimeError('No signed training queue')
def main(follow):
    co.verify();tr.setup(4811);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    with (D/'state'/'score.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks=q.jobs()
        while tasks:
            ready=[s for s in tasks if tr.path(s).with_suffix('.json').exists()]
            if not ready:
                if not follow or (D/'state'/'trained.json').exists():raise RuntimeError(tasks)
                wait_check();time.sleep(6);continue
            for spec in ready:predict(spec);tasks.remove(spec)
        while follow and not (D/'state'/'trained.json').exists():wait_check();time.sleep(3)
        report()
if __name__=='__main__':main('follow'in sys.argv)
