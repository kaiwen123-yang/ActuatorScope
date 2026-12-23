"""Separate arithmetic and provenance checks on the archived P1O predictions. CPU only."""
import json,sys,time,os,fcntl
from pathlib import Path
import numpy as np
from scipy.stats import t as student
import p1o_score as o
from p1o_score import D,m,batch,tr,co
HERE=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def equal(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=2e-8)
def effect(y):
    q=y[...,3].astype(np.float64)
    return (q[:,1:]-q[:,0,None])*1000.
def metric(y,a):
    d=(effect(a)-effect(y)).reshape(len(y),30)
    return np.linalg.norm(d,axis=-1)/np.sqrt(30.)
def check_inputs():
    teachers=read(D/'state'/'teachers.json')
    assert teachers['generator']==co.sha(m.__file__)
    assert teachers['train']==524288 and teachers['rows']==535936
    assert len(set(x[0]for x in m.TAGS.values()))==len(m.TAGS)
    for tag in m.TAGS:
        meta=teachers['files'][tag]
        assert meta['sha']==co.sha(m.path(tag)) and meta['sig']==m.stamp(tag)
    packs=read(D/'state'/'pack.json')
    assert len(packs['files'])==74
    for tag,digest in packs['files'].items():assert digest==tr.data.verify(tag,True)
    assert len(read(D/'reports'/'checks.json')['result'])==11
    for nm,code in [('stream','p1n.py'),('interaction','p1n_pair.py')]:
        result=read(D/'reports'/(nm+'.json'))
        assert result['code']==co.sha(HERE/code)
        if nm=='stream':
            assert result['data']==co.sha(m.path('stream'))
            for mode,q in result['latency_ms'].items():
                with np.load(D/'scores'/('latency_'+mode+'.npz'))as ar:
                    ms=ar['ms'][q['warm']:]
                    equal(np.percentile(ms[:,2],99),q['total']['p99'])
                    assert len(ms)==q['n']==224 and (ms[:,2]>=20).sum()==q['over20']
                    equal(ms[:,0]+ms[:,1],ms[:,2])
        else:
            for mode,weights in result['weights'].items():
                assert weights==[batch.receipt(batch.job(mode,s=s))['sha']for s in tr.SEEDS]
    return teachers['rows']
def main():
    co.verify()
    count=check_inputs()
    if sys.argv[1:]==['inputs']:
        print('inputs passed',count,flush=True);return
    reports=D/'reports'
    receipt=read(D/'state'/'scored.json')
    assert receipt['source']==o.signature()
    for name,digest in receipt['results'].items():assert co.sha(reports/(name+'.json'))==digest
    summary=read(reports/'primary.json')
    rows=read(reports/'capacity.json')['trained']
    assert len(rows)==60 and len(set(v['weight']for v in rows.values()))==60
    assert sum(v['step']for v in rows.values())==184320
    checked=0;paired=0;win=0;roots={}
    for tag in m.TEST:
        y=m.read(tag,['truth'])['truth']
        truth=summary['roots'][tag]
        assert len(y)==truth['n']==1024
        scores={}
        for spec in batch.jobs():
            key=tr.key(*spec)
            if tag==m.TEST[0]:assert o.check(spec)['sha']==rows[key]['prediction']
            with np.load(o.archive(spec),allow_pickle=False)as pack:
                a=pack[tag]
                assert a.shape==(len(y),4,10,6) and np.isfinite(a).all()
                np.testing.assert_allclose(a[:,1,:2],a[:,3,:2],rtol=.0001,atol=.0001)
                v=metric(y,a)
                equal(v.mean(),rows[key]['effects'][tag])
                scores[key]=v;checked+=1
        a,b=[o.ph.load(k,tag) for k in ('base','bend')]
        cost=np.concatenate([a['cost'],b['cost']],1)
        values=np.concatenate([a['physical'],b['physical']],1)
        # Same single-precision normalization as the benchmark.
        prob=np.exp((cost.min(1)[:,None]-cost)*48);prob/=prob.sum(1)[:,None]
        baseline={'best':metric(y,values[np.arange(len(y)),cost.argmin(1)]),
                  'soft':metric(y,(prob[:,:,None,None,None]*values).sum(1))}
        with np.load(D/'scores'/('paired_'+tag+'.npz'))as paired_file:
            for mode in (*batch.LEARN,*batch.DIRECT):
                v=np.mean([scores[tr.key(*batch.job(mode,s=s))] for s in tr.SEEDS],0)
                equal(v,paired_file[mode])
                equal(v.mean(),truth['metrics'][mode]['primary'])
            for mode,v in baseline.items():equal(v,paired_file[mode])
            if tag in o.ROOTS:
                for mode in o.CONTROLS:
                    delta=paired_file[mode]-paired_file['joint']
                    lower=delta.mean()+student.ppf(.025/18,1023)*delta.std(ddof=1)/32
                    equal(lower,truth['pairs'][mode]['lower']);paired+=1;win+=int(lower>0)
            roots[tag]=[float(paired_file[k].mean())for k in ('best','joint','gru','attention')]
    assert checked==540 and paired==18 and win==summary['positive']
    assert summary['matched_guard']==(roots['m8'][1]<=roots['m8'][0]*1.05)
    obj=dict(source=co.sha(__file__),score=co.sha(D/'state'/'scored.json'),scope='synthetic development only',
        inputs=count,models=len(rows),steps=summary['updates'],root_models=checked,paired=paired,positive=win,
        tag_order=['best','joint','gru','attention'],roots=roots,
        artifacts={k:co.sha(reports/(k+'.json'))for k in ('primary','capacity','curves','checks','stream','interaction','eta','pilot')})
    co.write(D/'state'/'audit.json',obj);print('P1JO VERIFIED',obj,flush=True)
if __name__=='__main__':
    with (D/'state'/'verify.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
