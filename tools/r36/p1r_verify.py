"""P1R independent arithmetic and receipt audit. Never optimize from a score."""
import numpy as np
from scipy.stats import t as student
from pathlib import Path
import sys,fcntl,json
import p1r_score as s
import p1r_probe as ap
import p1r_online as live
from p1r_score import d,q,tr,co,D,A,C,TEST,read
def near(a,b):np.testing.assert_allclose(a,b,atol=3.e-7,rtol=3.e-7)
def check_sources():
    raw=read(D/'state'/'generated.json')
    assert raw['parents']==43264 and raw['code']==d.sign()
    assert len({v[0]for v in d.TAGS.values()})==len(d.TAGS)
    fitted={k:read(D/'state'/(k+'.json'))for k in ('base','bend','world','packed')}
    for tag in d.ORDER:
        assert raw['files'][tag]==co.sha(d.path(tag))
        for k in ('base','bend'):assert fitted[k]['files'][tag]==co.sha(A.world.fit.path(k,tag))
        assert fitted['world']['files'][tag]==co.sha(A.world.path(tag))
        for active in (True,False):
            f=A.path(tag,active)
            assert fitted['packed']['files'][f.name]==co.sha(f)
            assert read(f.with_suffix('.json'))['world']==co.sha(A.world.path(tag))
    pilots=read(D/'state'/'pilots.json')
    for spec in q.jobs():assert pilots[tr.key(spec)]==q.pilot(spec)
    print('AUDIT inputs',raw['parents'],len(fitted['packed']['files']),flush=True)
def value(y):
    q0=y[...,3].astype(float)*1.e3
    return np.diff(q0[:,:,[0,1,0,2,0,3]],axis=2)[:,:,::2].reshape(len(y),3,30)
def norm(x):return np.linalg.norm(x,axis=-1)/np.sqrt(30.)
def contrasts(error):
    return dict(main=.5*(norm(error[::2])+norm(error[1::2])),changed=norm(error[1::2]),
                interaction=norm(error[1::2]-error[::2]))
def from_predictions(tag):
    truth=d.load(tag,['truth'])['truth'];target=value(truth)
    raw={};num=0
    for spec in q.jobs():
        with np.load(s.path(spec))as box:
            for use in s.views(spec):
                name=s.mode(spec)
                if name=='fixed':name='test_only'if use else 'fixed'
                elif not use:name='train_only'
                z=box[s.key(tag,use)]
                assert z.shape==truth.shape and np.isfinite(z).all()
                np.testing.assert_allclose(z[:,:,1,:2],z[:,:,3,:2],rtol=.0002,atol=.0004)
                raw.setdefault(name,[]).append(contrasts(value(z)-target));num+=1
    for name,z in s.physical(tag).items():raw[name]=[contrasts(value(z)-target)]
    return {k:{v:np.mean([row[v]for row in rows],0)for v in rows[0]}for k,rows in raw.items()},num,contrasts(-target)
def verify_forecasts():
    rec=read(D/'state'/'scored.json')
    assert rec['source']==s.sign()
    for k,x in rec['hashes'].items():assert x==co.sha(D/'reports'/(k+'.json'))
    result=read(D/'reports'/'main.json')
    trained=read(D/'reports'/'runs.json')
    assert len(trained['models'])==17 and trained['updates']==34816
    for spec in q.jobs():
        r=trained['models'][tr.key(spec)]
        assert r['pred']==s.cert(spec)['sha'] and r['history']==tr.receipt(spec)['history']
    assert len({v['sha']for v in trained['models'].values()})==17
    count=won=tests=0
    for tag in TEST:
        group=result['roots'][tag]
        v,n,zero=from_predictions(tag);count+=n
        assert len(v['joint']['main'])==1024
        for model,values in v.items():
            for key,a in values.items():near(a.mean(0),group['methods'][model][key])
        f=D/'pred'/('paired_'+tag+'.npz')
        assert co.sha(f)==group['sha']
        with np.load(f)as raw:
            for case,field,idx in s.cases(tag):
                for k in v:near(v[k][field][:,idx],raw[k+'_'+case])
                if tag=='exact':continue
                for k in ('fixedphys','map','soft','gru',*(['zero']if tag.startswith('rest')else [])):
                    z=(zero if k=='zero'else v[k])[field][:,idx]-v['joint'][field][:,idx]
                    b=group['tests'][k+'_'+case]
                    low=z.mean()+student.ppf(.025/38,1023)*z.std(ddof=1)/32
                    near(z.mean(),b['gain']);near(low,b['lower'])
                    tests+=1;won+=int(low>0)
    assert tests==38 and won==result['passed']and count==184
    guard=result['roots']['exact']['methods']
    assert result['protected']==(guard['joint']['main'][2]<=1.05*guard['fixedphys']['main'][2])
    return dict(main_models=17,trained_parent_epochs=17*16*32768,updates=34816,root_conditions=count,
                tests=tests,passed=won,protected=result['protected'])
def verify_probe():
    f=D/'reports'/'probe.json'
    assert read(D/'state'/'probed.json')['sha']==co.sha(f)
    result=read(f);assert result['source']==ap.signature()
    truth=d.load('probe',['probe_label','probe_truth'])
    counts={}
    for mode,sha in result['archives'].items():
        path=D/'pred'/('policy_'+mode+'.npz');assert co.sha(path)==sha
        with np.load(path)as z:
            np.testing.assert_array_equal(z['active_probe'],z['masked_probe'])
            np.testing.assert_array_equal(z['fixed_probe'],z['blindpulse_probe'])
            np.testing.assert_array_equal(z['active_probe']>0,z['matched_probe']>0)
            assert (z['active_probe'][z['ambiguity']<.02]==0).all()
            n=len(z['active_probe']);assert n==(1 if mode=='physical'else 3)
            if n==3:assert result['weights'][mode]==[tr.receipt(q.spec(mode,seed=j))['sha']for j in tr.SEEDS]
            ids=np.arange(2048)
            for choice in ('guard','open'):
                costs={}
                for k in ap.POLICIES:
                    full=[];loads=[]
                    for i in range(n):
                        p=z[k+'_probe'][i];a=z[k+'_'+choice][i]
                        assert np.isin(p,[0,1,2]).all()and np.isin(a,[0,1,2,3]).all()
                        y=np.concatenate([truth['probe_label'][ids,p],truth['probe_truth'][ids,p,a]],1).astype(float)
                        full.append(1000*np.linalg.norm(y[...,3],axis=1)/np.sqrt(14.))
                        loads.append(np.stack([fn(y[:,-l:,c]) for l in (10,14)for c in (5,4)for fn in
                          (lambda x:np.max(abs(x),1),lambda x:np.sqrt((x*x).mean(1)))],1))
                    costs[k]=np.mean(full,0).reshape(-1,2).mean(1)
                    score=result['stats'][mode]['policies'][choice][k]
                    near(costs[k].mean(),score['full']);near(np.mean(loads,(0,1)),score['burden'])
                for k in ('masked','wait','matched','fixed'):
                    diff=costs[k]-costs['active']
                    lower=diff.mean()+student.ppf(.025/8,1023)*diff.std(ddof=1)/32
                    near(lower,result['stats'][mode]['comparisons'][choice+'_'+k]['lower'])
            counts[mode]=dict(triggered=int((z['active_probe']>0).sum()),rows=n*2048)
    return counts
def main():
    co.verify();check_sources()
    if sys.argv[1:]==['inputs']:return
    main=verify_forecasts();probe=verify_probe()
    online=read(D/'reports'/'online.json')
    assert online['source']==live.sign()and len(online['checks'])==6
    assert max(online['masked_drift'])<.0002
    for name,r in online['checks'].items():
        assert tr.receipt(q.spec(name.split('_')[1]))['sha']==r['weights']and r['clock']['n']==100
    signed=dict(source=co.sha(__file__),synthetic=True,hardware=False,**main,probe=probe,
       files={k:co.sha(D/'reports'/(k+'.json'))for k in ('main','runs','online','probe')})
    co.write(D/'state'/'audit.json',signed)
    print('VERIFIED',signed,flush=True)
if __name__=='__main__':
    with (D/'state'/'audit.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
