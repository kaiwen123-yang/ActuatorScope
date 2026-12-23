"""Independent arithmetic audit of the two main learned systems and the matched-ranking uncertainty.
Read-only predictions. Each resample draws whole device pairs and restores the fixed percentage.
"""
import numpy as np
import sys,os,time,subprocess as sp,math
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binom,t
from scipy.special import expit
import p1s_score as s
from p1s_score import d,D,co,tr,TEST,C,pred,read
R=D/'reports'
REPS=2500
def independent(y):
    q=y[...,3].astype('d')
    i=y[...,5].astype('d')
    b=y[...,4].astype('d')
    measure=lambda x:np.linalg.norm(x,axis=-1)/np.sqrt(10)
    v=np.stack([-1000*measure(q),abs(i).max(-1),measure(i),abs(b).max(-1),measure(b)],-1)
    return v-v[:,:1]
def ranking(y,cmd,rule,r):
    if rule=='wave':
        z=independent(y)/[8,.32,.20,.23,.14]
        v=.02*np.tanh(z[...,0])-z[...,1:].max(-1)
    else:
        r=r.astype('d')
        v=np.logaddexp(0.,-r[...,10])-np.logaddexp(0.,-r[...,11])
        v+=np.log(.1+np.logaddexp(0.,r[...,0]-.5*r[...,5]))/2
        v-=np.maximum(r[...,1:5]+r[...,6:10],0).max(-1)/2
    v[np.max(abs(cmd-cmd[:,:1]),axis=-1)<=1e-7]=-np.inf
    ix=v.argmax(-1)
    score=np.max(v,-1)
    assert np.isfinite(score).all()
    return ix,score
def resample(ix,score,truth,counts):
    n=len(ix)
    at=np.arange(n)
    order=np.lexsort((at,-score))
    limit=math.ceil(n/10)
    vals=truth[at,ix][order]
    basis=np.c_[(vals[:,1:]>1e-7).any(-1),vals[:,0]]
    results=[]
    for i in range(0,len(counts),128):
        times=counts[i:i+128,order//2]
        total=times.cumsum(axis=1,dtype='i4').clip(max=limit)
        chosen=np.diff(total,axis=1,prepend=0)
        assert (chosen.sum(1)==limit).all()
        results.append(chosen@basis/n)
    return np.concatenate(results)
def validate_threshold(info):
    # Reconstruct the acceptance test through the binomial CDF instead of beta.ppf.
    n=info['changed_parents'];k=info['bad_parents']
    alpha=.025/3
    if 0<=k<n:
        np.testing.assert_allclose(binom.cdf(k,n,info['upper']),alpha,atol=1.e-10)
    else:assert info['upper']==1
    yes=info['change']>=.1 and n>0 and binom.cdf(k,n,.05)<=alpha and info['lower']>0 and max(info['burden'])<=1e-8
    assert bool(yes)==info['pass_check']
def audit(tag):
    obs=d.read(tag,['truth','plans'])
    y=obs['truth'];cmd=obs['plans'][:,2];n=len(y);parents=n//2
    truth=independent(y[:,2])
    np.testing.assert_allclose(truth,C.signal(y[:,2]),atol=2e-12)
    rng=np.random.default_rng([20356,d.TAGS[tag][0]])
    sampled=rng.multinomial(parents,np.ones(parents)/parents,size=REPS if tag!='check'else 18).astype('i2')
    counts=np.concatenate((np.ones((1,parents),'i2'),sampled))
    samples={};diagnostics={};p1=[]
    for mode in ('abc','gru'):
        rec=read(s.rec_file(mode))['roots'][tag]
        diagnostic=[];raw=[]
        with np.load(s.raw_file(mode,tag))as box:
            choices={k:box[k]for k in box.files if k.startswith('choice_')}
        for k,spec in enumerate(s.items(mode)):
            a=pred.forecast(spec,tag)
            weight=tr.receipt(spec)
            meta=read(pred.path(spec,tag).with_suffix('.json'))
            assert meta['threshold']==co.sha(pred.calibrator(spec))
            assert weight['sha']==meta['model']
            q=a['y'][:,:,:4,:,3].astype(float)-y[:,:,:4,:,3]
            e=(q[:,:,1:]-q[:,:,:1])*1000.
            l2=lambda x:np.linalg.norm(x.reshape(*x.shape[:2],30),axis=-1)/np.sqrt(30)
            all_err=l2(e)
            raw.append(dict(average=all_err.reshape(parents,2,3).mean(1),changed=all_err[1::2],
                         interaction=l2(e[1::2]-e[::2])))
            yy=a['y'][:,2];r=a['risk'][:,2].astype(float)
            active=np.max(abs(cmd-cmd[:,:1]),axis=-1)>1e-7
            z=truth[active];rr=r[active]
            fail=(z[:,1:]>1e-7).any(-1);win=~fail&(z[:,0]>.01)
            center=rr[:,:5]*[8,.32,.20,.23,.14]
            spread=rr[:,5:10]*[8,.32,.20,.23,.14]
            adverse=(z-center)*[-1.,1.,1.,1.,1.]
            diagnostic.append(dict(n=len(z),brier_risk=float(np.mean((expit(rr[:,10])-fail)**2)),
                brier_win=float(np.mean((expit(rr[:,11])-win)**2)),risk_bias=float(expit(rr[:,10]).mean()-fail.mean()),
                mae=np.mean(abs(center-z),0).tolist(),percentile_hit=np.mean(adverse<=spread,0).tolist()))
            for width in (4,8):
                for rule in ('wave','learn'):
                    ix,score=ranking(yy[:,:width],cmd[:,:width],rule,r[:,:width])
                    a_sorted=np.lexsort((np.arange(n),-score))
                    for rate in (1,5,10,20):
                        take=a_sorted[:math.ceil(n*rate/100)]
                        test=np.zeros(n,int);test[take]=ix[take]
                        np.testing.assert_array_equal(test,choices[f'choice_{width}_{rule}{rate}'][k])
                    if rule=='learn':
                        selected=read(pred.calibrator(spec))['locks'][str(width)]['chosen']
                        act=np.zeros(n,int)if selected is None else np.where(score>=selected['threshold'],ix,0)
                        np.testing.assert_array_equal(act,choices[f'choice_{width}_locked'][k])
                        stats=rec['decision'][str(width)]['locked']['seeds'][k]
                        v=truth[np.arange(n),act]
                        np.testing.assert_allclose(v[:,0].mean(),stats['gain'],atol=2e-12)
                        np.testing.assert_allclose(v[:,1:].mean(0),stats['burden'],atol=2e-12)
                        g=(v[::2,0]+v[1::2,0])/2
                        low=g.mean()-t.isf(.025/3,parents-1)*g.std(ddof=1)/np.sqrt(parents)
                        np.testing.assert_allclose(low,stats['lower'],atol=2e-12)
                        assert stats['changed_parents']==(act.reshape(-1,2)!=0).any(1).sum()
                        assert stats['bad_parents']==(v[:,1:].reshape(-1,8)>1e-7).any(1).sum()
                        validate_threshold(stats)
                    if width==8 and (rule=='learn'or mode=='abc'):
                        estimates=resample(ix,score,truth,counts)
                        samples.setdefault(mode+'_'+rule,[]).append(estimates)
        diagnostics[mode]=diagnostic
        for name,key,at in s.cases(tag):
            vals=np.mean([v[key][:,at]for v in raw],0)
            signed=s.arr(mode,tag,[name])[name]
            np.testing.assert_allclose(vals,signed,rtol=1e-9,atol=1e-10)
            p1.append({'mode':mode,'case':name,'parents':len(vals),'mrad':float(vals.mean())})
    output={k:np.mean(v,0)for k,v in samples.items()}
    for key,v in output.items():
        mode,rule=key.split('_')
        row=read(s.rec_file(mode))['roots'][tag]['decision']['8'][rule+'10']
        np.testing.assert_allclose(v[0],[row['bad'],row['gain']],atol=1e-10)
    deltas={k:(v-output['abc_learn'])*[1.,-1.]for k,v in output.items()if k!='abc_learn'}
    print('Verified',tag,'parents',parents,len(p1),flush=True)
    return (dict(calibration=diagnostics,motion=p1),deltas)
def interval(delta):
    lo,hi=np.percentile(delta[1:],[2.5,97.5],axis=0)
    return {key:dict(delta=float(delta[0,i]),lo=float(lo[i]),hi=float(hi[i]))for i,key in enumerate(('violations_removed','gain_added_mrad'))}
def main(follow):
    co.verify()
    while not (R/'early.json').exists():
        if not follow or (sp.run(['tmux','has-session','-t','as-p1sscore2'],capture_output=True).returncode and not (R/'early.json').exists()):raise RuntimeError('No primary aggregate')
        time.sleep(10)
    orig=read(R/'early.json')
    assert orig['source']==s.sign() and orig['results']==s.comparisons()
    for mode,sha in orig['rows'].items():
        assert sha==co.sha(s.rec_file(mode))
        s.validate(mode)
        for spec in s.items(mode):
            h=pred.cert(spec)
            assert all(co.sha(pred.path(spec,k))==v for k,v in h['paths'].items())
    tags=(*TEST,'check')
    with ProcessPoolExecutor(int(os.environ.get('S_AUDIT','7')))as pool:
        all_info=dict(zip(tags,pool.map(audit,tags)))
    stats={key:{k:interval(v)for k,v in all_info[key][1].items()}for key in TEST}
    for k in ('abc_wave','gru_learn'):
        stats.setdefault('equal_root_mean',{})[k]=interval(np.mean([all_info[x][1][k]for x in TEST],axis=0))
    co.write(R/'audit.json',dict(code=[co.sha(__file__),*s.sign()],input=co.sha(R/'early.json'),resamples=REPS,
        scope='descriptive 95 percent stratified paired bootstrap with re-ranking, averaging 3 training seeds',
        evidence={k:v[0]for k,v in all_info.items()},bootstrap=stats))
    print('BOOTSTRAP',stats['equal_root_mean'],flush=True)
if __name__=='__main__':main('follow'in sys.argv)
