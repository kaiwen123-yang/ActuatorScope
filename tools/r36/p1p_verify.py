"""Independent arithmetic on predictions, seeds, parents, outcome-free input signatures."""
import numpy as np
from scipy.stats import t as student
import sys,fcntl,json
from pathlib import Path
import p1p_score as s
import p1p_stream as stream
from p1p_score import q,co,tr,d,D,read
def equal(x,y):np.testing.assert_allclose(x,y,atol=2e-7,rtol=2e-7)
def source():
    r=read(D/'state'/'generated.json')
    assert len(d.TAGS)==61 and r['unique']==422528 and r['code']==d.sign()
    for k,item in r['tags'].items():
        assert item['sha']==co.sha(d.label(k)) and item['sig']==d.stamp(k)
    totals={}
    for kind,keys in [('rich',d.TRAIN),('ordinary',d.ORIGINAL),('test',d.TEST)]:
        totals[kind]={k:sum(r['tags'][name][k]for name in keys)for k in ('rows','parents','paired_rows')}
    assert totals['rich']['parents']==212992 and totals['test']['parents']==18432
    packs=read(D/'state'/'packed.json')
    counts={}
    for tag in d.ORDER:
        assert packs['files'][tag]==co.sha(tr.pack.file(tag))
        x,c,f,y,w=tr.pack.load(tag,deep=True)
        assert x.shape==(len(c),48,14)and np.all(x[:,:28,10:]==0.) and np.all(x[:,28:,13]==1.)
        assert np.all(f[:,1,:2]==f[:,3,:2])
        assert w.sum()==r['tags'][tag]['paired_rows']
        counts[tag]=int(((c[:,8]==1)&(c[:,0]>.46212637424468994)).sum())
        assert np.isfinite(y).all()
    for kind in ('base','bend'):
        r=read(D/'state'/(kind+'.json'))
        assert len(r['files'])==len(d.ORDER)
        assert all(sha==co.sha(s.fit.path(kind,k))for k,sha in r['files'].items())
    return dict(sample=totals,high_bend={k:sum(counts[x]for x in tags)for k,tags in
                         [('rich',d.TRAIN),('ordinary',d.ORIGINAL),*[(tag,[tag])for tag in d.TEST]]})
def values(y):
    q=y[:,:,:,3].astype(np.float64)
    return (np.diff(q[:,[0,1,0,2,0,3]],axis=1)[:,::2]*1e3).reshape(len(y),30)
def norm(x):return np.linalg.norm(x,axis=-1)/np.sqrt(30.)
def measure(err,paired):
    out={'primary':norm(err).reshape(-1,4 if paired else 1).mean(1)}
    if paired:
        short=err[1::4]-err[0::4]
        long=err[3::4]-err[2::4]
        out.update(short=norm(short),long=norm(long),contrast=norm(short-long))
    return out
def checks():
    obj=source()
    score=read(D/'state'/'scored.json')
    assert score['source']==s.signature()
    for k,key in score['results'].items():assert co.sha(D/'reports'/(k+'.json'))==key
    summary=read(D/'reports'/'main.json')
    runs=read(D/'reports'/'runs.json')['models']
    assert len(runs)==len({r['weight']for r in runs.values()})==28
    assert sum(r['steps']for r in runs.values())==159744
    assert sum(r['seen']for r in runs.values())==163577856
    checks=tests=passed=0
    for tag in d.TEST:
        paired=tag in s.PAIRS
        report=summary['roots'][tag]
        obs=d.read(tag,['truth','group'])
        truth=values(obs['truth'])
        if paired:assert np.all(obs['group'].reshape(-1,4)==obs['group'][::4,None])
        f=D/'scores'/(tag+'.npz')
        assert co.sha(f)==report['archive']
        records={}
        for spec in q.jobs():
            r=runs[tr.name(spec)]
            if tag==d.TEST[0]:
                a=s.verify(spec)
                assert a['sha']==r['forecast']and r['weight']==a['weight']
                assert r['curve']==tr.receipt(spec)['curve']and len(r['curve'])==spec[3]
            with np.load(s.archive(spec))as p:
                pred=p[tag]
                assert np.isfinite(pred).all()
                vals=measure(values(pred)-truth,paired)
                equal(vals['primary'].mean(),r['summary'][tag]['primary'])
                if paired:equal(vals['long'].mean(),r['summary'][tag]['long']['error'])
                records.setdefault(s.group(spec),[]).append(vals);checks+=1
        a,b=[s.fit.load(k,tag)for k in ('base','bend')]
        cost=np.concatenate([a['cost'],b['cost']],1);y=np.concatenate([a['physical'],b['physical']],1)
        prob=np.exp(48*(cost.min(1,keepdims=True)-cost));prob/=prob.sum(1,keepdims=True)
        records['soft']=[measure(values((prob[:,:,None,None,None]*y).sum(1))-truth,paired)]
        records['best']=[measure(values(y[np.arange(len(y)),cost.argmin(1)])-truth,paired)]
        with np.load(f)as rows:
            for mode in ('best','soft',*s.ALL):
                part=records[mode]
                for k in part[0]:
                    v=np.mean([z[k]for z in part],0)
                    equal(v,rows[mode+'_'+k])
                    r=report['metrics'][mode][k]
                    equal(v.mean(),r if k=='primary'else r['error'])
            if paired:equal(measure(-truth,True)['long'],rows['zero_long'])
            for k,res in report['comparison'].items():
                name='_long'if paired else '_primary'
                diff=rows[k+name]-rows['port'+name]
                n=len(diff)
                assert n==report['n']==res['n']
                lo=diff.mean()+student.ppf(.025/21,n-1)*diff.std(ddof=1)/np.sqrt(n)
                equal(lo,res['lower']);equal(diff.mean(),res['gain'])
                tests+=1;passed+=int(lo>0)
    assert checks==280 and tests==21 and passed==summary['passed']
    correct=summary['roots']['exact']['metrics']
    assert summary['protected']==(correct['port']['primary']<=1.05*correct['best']['primary'])
    o=read(D/'state'/'stream.json');y=read(D/'reports'/'stream.json')
    assert o['sha']==co.sha(D/'reports'/'stream.json')and y['source']==o['code']==stream.code()
    assert y['input']['sha']==co.sha(D/'tmp'/'online.npz')
    for k,z in y['weights'].items():assert z==[tr.receipt(q.job(k,seed=j))['sha']for j in tr.SEEDS]
    with np.load(D/'tmp'/'latency.npz')as z:
        ms=z['ms'][16:]
        equal(ms[:,0]+ms[:,1],ms[:,2])
        equal(np.quantile(ms[:,2],.99),y['latency']['total']['p99'])
    obj.update(code=co.sha(__file__),root_models=checks,comparisons=tests,passed=passed,
       models=28,updates=159744,seen=163577856,eligible=bool(passed==21 and summary['protected']),
       evidence={k:co.sha(D/'reports'/(k+'.json'))for k in ('pilot','numerics','main','runs','stream')})
    co.write(D/'state'/'audit.json',obj)
    print('VERIFIED',obj,flush=True)
if __name__=='__main__':
    co.verify()
    with (D/'state'/'verify.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['inputs']:print(source(),flush=True)
        else:checks()
