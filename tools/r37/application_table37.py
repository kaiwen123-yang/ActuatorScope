"""Compare delay-aware physical and neural models and independently assigned service times."""
import numpy as np
from base37 import D,SEEDS,sha,get,load,pair
from application37 import OUT,COUNT,SIZE,data,visible,rate
from comparison37 import summarize,contrast
from joint_table37 import METRICS

PRIMARY=(*METRICS[:9],*METRICS[10:],'failed','harm')
TIMED=('gain_mrad','qualified','failed','harm')
MODES=('cloud','port','weighted','full','composed','full_fast','full_slow','composed_fast','composed_slow')


def group(mode,seed,tag,start,values):
    if mode in ('full','composed'):
        key=f'{mode}_{seed}_{tag}_{start}'
        f=rate.OUT/(key+'_score.npz')
        assert get(rate.OUT/(key+'.json'))['score']==sha(f)
        r=load(f)
        label='g4_project_'
        gain=r[label+'delta']
        row={k:gain[:,i]for i,k in enumerate(METRICS)}
        row.update({k:r[label+k]for k in ('failed','harm')})
        # This additional statistic was not present on the old nominal score.
        trial=rate.OUT/(key+'.npz')
        assert sha(trial)==get(rate.OUT/(key+'.json'))['trace']
        arr=load(trial,'g4_project_trace')['g4_project_trace']
        ref,base,past=values
        ix=slice(start*2,(start+SIZE)*2)
        d=base[ix]-rate.cost37.costs(arr,ref[ix],past[ix])
        np.testing.assert_array_equal(pair(d),gain)
        breach=(d[:,1:9]<-1.e-7).any(1)|(d[:,10:]<-1.e-7).any(1)
        row['qualified']=pair(d[:,0]*(~breach))
        stats=r[label+'latency']
        four=np.full(SIZE,4.)
        none=np.zeros(SIZE)
        row.update(requested=four,skipped=none,late=none,applied=four,ms=pair(stats.mean(1)))
        return row
    source='port'if mode=='weighted'else mode.split('_')[0]
    key=f'{source}_{seed}_{tag}_{start}'
    f=OUT/(key+'_score.npz')
    rec=get(OUT/(key+'.json'))
    assert sha(f)==rec['score'] and sha(OUT/(key+'.npz'))==rec['trace']
    v=load(f)
    d=v[mode+'_delta']
    row={k:d[:,i]for i,k in enumerate(METRICS)}
    row.update({k:v[mode+'_'+k]for k in ('failed','harm','qualified')})
    for i,k in enumerate(('requested','skipped','late','applied','ms')):
        row[k]=v[mode+'_timing'][:,i]
    return row


def table():
    groups=[];by_seed=[];tests=[];tails=[]
    for tag in data.P2:
        ref=visible(tag)['ref'][:COUNT*2,:20].astype('d')
        past=data.hidden(tag)['past'][:COUNT*2]
        f=rate.ORIGINAL/f'dev_{tag}.npz'
        assert sha(f)==get(f.with_suffix('.json'))['sha']
        base=rate.cost37.costs(load(f,'trace')['trace'][:COUNT*2],ref,past)
        raw=(ref,base,past)
        panel={}
        for m in MODES:
            series=[]
            for s in ((0,)if m=='cloud'else SEEDS):
                z=[group(m,s,tag,i,raw)for i in range(0,COUNT,SIZE)]
                a={k:np.concatenate([v[k]for v in z])for k in z[0]}
                assert all(len(v)==COUNT and np.isfinite(v).all()for v in a.values())
                series.append(a)
                by_seed.append(dict(root=tag,model=m,seed=s,parents=COUNT,**{k:value.mean()for k,value in a.items()}))
            v=panel[m]={k:np.stack([z[k]for z in series])for k in series[0]}
            groups.append(dict(root=tag,model=m,parents=COUNT,seeds=len(series),**{k:j.mean()for k,j in v.items()}))
            for k in ('gain_mrad','qualified'):
                tails.append(dict(root=tag,model=m,field=k,**contrast(v[k].mean(0))))
        def test(x,y,fields,n):
            for k in fields:
                d=(panel[x][k]-panel[y][k]).mean(0)
                if k in ('harm','failed'):d=-d
                tests.append(dict(root=tag,first=x,second=y,metric=k,family=n,**contrast(d,n)))
        for rival in ('cloud','port','weighted'):
            test('full',rival,PRIMARY,180)
        for x,y in [('full_fast','full'),('composed_slow','composed'),('full_fast','composed_slow')]:
            test(x,y,TIMED,48)
    assert sum(v['family']==180 for v in tests)==180
    assert sum(v['family']==48 for v in tests)==48
    summarize(OUT/'report',dict(clock=groups,seeds=by_seed,tests=tests,tails=tails))


if __name__=='__main__':
    table()
