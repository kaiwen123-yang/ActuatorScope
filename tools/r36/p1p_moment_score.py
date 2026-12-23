"""Fresh paired secondary check. Score all candidates on the same unseen development objects."""
import sys,json,fcntl
import torch as t
import numpy as np
from scipy.stats import t as student
import p1p_score as s
import p1p_moment_train as mt
import p1p_newroots as fresh
from p1p_newroots import co,E,D
from p1p_verify import values,measure
def pair(other,test):
    x=other-test
    n=len(x)
    assert n in (512,1024)
    mu=float(x.mean())
    lo=mu-student.ppf(1-.025/30,n-1)*x.std(ddof=1)/np.sqrt(n)
    return dict(n=n,gain=mu,lower=float(lo),worse=int((x<-1e-6).sum()))
def origin(k,seed):
    if k in mt.MODES:return mt.receipt(k,seed)['sha']
    return s.tr.receipt(s.q.job(k,seed=seed))['sha']
@t.inference_mode()
def run():
    s.tr.setup(4711)
    data=s.read(E/'data.json')
    assert data['source']==fresh.sign()
    assert s.read(E/'trained.json')['weights']==[origin(k,j)for j in s.tr.SEEDS for k in mt.MODES]
    modes=(*mt.MODES,*s.q.PRIMARY)
    sha={k:[origin(k,j)for j in s.tr.SEEDS]for k in modes}
    models={k:[mt.load(k,j)if k in mt.MODES else s.tr.load(s.q.job(k,seed=j))for j in s.tr.SEEDS]for k in modes}
    tags={};total=won=0;checks={}
    for tag in fresh.TAGS:
        item=fresh.fetch(tag)
        assert data['hashes'][tag]==co.sha(fresh.file(tag))
        paired=tag in s.PAIRS
        n=len(set(item['group']))
        assert n==(512 if paired else 1024)
        x,c,v=[t.from_numpy(item[k]).cuda()for k in ('x','c','plan')]
        predictions={}
        for k,variants in models.items():
            yy=[]
            for seed,m in zip(s.tr.SEEDS,variants):
                y=t.cat([m(*row)for row in zip(x.split(128),c.split(128),v.split(128))])
                assert t.isfinite(y).all()
                t.testing.assert_close(y[:,1,:2],y[:,3,:2],atol=.0001,rtol=.0001)
                # Keep the inference layout fixed for causality. Separately quantify cross-layout drift.
                prefix={}
                for block in (32,128):
                    changed=v[:block].clone();changed[:,:,6:]*=-1.
                    before=m(x[:block],c[:block],v[:block])
                    after=m(x[:block],c[:block],changed)
                    t.testing.assert_close(before[:,:,:6],after[:,:,:6],atol=0.,rtol=0.)
                    if block==128:t.testing.assert_close(before,y[:128],atol=0.,rtol=0.)
                    prefix[block]=before[:32]
                drift=(prefix[32]-prefix[128]).abs()
                checks[f'{tag}_{k}_{seed}']=dict(prefix32=0.,prefix128=0.,
                   max_normalized=float(drift.max()),max_load_mrad=float(80*drift[...,3].max()))
                yy.append(y.cpu().numpy()*s.SCALES)
            predictions[k]=np.stack(yy)
        truth=item['truth'].astype(float);metrics={};raw={}
        for k,y in {**predictions,'best':item['best'][None],'soft':item['soft'][None]}.items():
            stats,r=s.score(truth,y,paired)
            # Reconstruct the per-object error by a separate 30-coordinate expression.
            compare=[measure(values(p)-values(truth),paired)for p in y]
            for a,b in r.items():
                np.testing.assert_allclose(b,np.mean([z[a]for z in compare],0),atol=1.e-7)
            metrics[k]=stats
            raw[k]=r['long'if paired else 'primary']
        if paired:raw['zero']=measure(-values(truth),True)['long']
        tests={}
        if tag!='exact':
            for k in ('best','gru','port','locked',*(['zero']if paired else [])):
                tests[k]=pair(raw[k],raw['moment'])
                total+=1;won+=int(tests[k]['lower']>0)
        f=E/'pred'/(tag+'.npz')
        co.save(f,**predictions)
        tags[tag]=dict(n=n,seed=fresh.FRESH[tag][0],metrics=metrics,pairs=tests,sha=co.sha(f))
        print(tag,[round(float(raw[k].mean()),5)for k in ('moment','locked','port','gru','best')],flush=True)
    assert sum(r['n']for r in tags.values())==7168 and total==30
    exact=tags['exact']['metrics']
    guard=exact['moment']['primary']<=exact['best']['primary']*1.05
    out=E/'reports'/'check.json'
    co.write(out,dict(source=co.sha(__file__),scope='P1P secondary synthetic hypothesis, separate new roots',
          weights=sha,data=data,batch_diagnostics=checks,primary=tags,total=total,positive=won,protected=guard,
          model_records={mt.key(k,j):mt.receipt(k,j)for k in mt.MODES for j in s.tr.SEEDS}))
    co.write(E/'scored.json',dict(sha=co.sha(out),positive=won,total=total,protected=guard))
    print('VERIFIED',won,total,guard,flush=True)
if __name__=='__main__':
    co.verify()
    with (D/'state'/'suppscore.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
