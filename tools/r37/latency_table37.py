"""Estimator and application-clock contrasts for the CPU two-rate study."""
from base37 import D,SEEDS,sha,load,get
import numpy as np
from comparison37 import summarize,contrast
from joint_table37 import METRICS
from latency37 import COUNT,SIZE,GAPS,STRATEGIES,OUT,data,T

NAMES=('full','composed')
PRIMARY=(*METRICS[:9],*METRICS[10:],'failed','harm')


def retrieve(tag,name,seed):
    pieces=[]
    for start in range(0,COUNT,SIZE):
        key=f'{name}_{seed}_{tag}_{start}'
        rec=get(OUT/f'{key}.json')
        f=OUT/f'{key}_score.npz'
        assert rec['trace']==sha(OUT/f'{key}.npz') and rec['score']==sha(f)
        pieces.append(load(f))
    return {k:(np.sum([z[k]for z in pieces],0)if k.endswith('_first')else
            np.concatenate([z[k]for z in pieces],0))for k in pieces[0]}


def evaluate():
    tables=[];seeds=[];tests=[];when=[];tails=[]
    for tag in data.P2:
        results={}
        for name in NAMES:
            data_by_seed=[retrieve(tag,name,seed)for seed in SEEDS]
            for gap in GAPS:
                for mode in STRATEGIES:
                    base=dict(root=tag,model=name,gap=gap,mode=mode,parents=COUNT)
                    prefix=f'g{gap}_{mode}_'
                    stack=lambda k:np.stack([x[prefix+k]for x in data_by_seed])
                    d=stack('delta')
                    assert d.shape==(3,COUNT,14)
                    costs={k:d[...,i]for i,k in enumerate(METRICS)}
                    costs.update({k:stack(k)for k in ('harm','failed','change','clean')})
                    results[name,gap,mode]=costs
                    first=stack('first')
                    assert np.all(first.sum(1)==COUNT*2) and not first[:,1:gap+1].any()
                    times=stack('latency')
                    assert times.shape==(3,COUNT*2,(T-1)//gap)
                    report=lambda a:dict(decisions=a.size,median_ms=np.median(a),p95_ms=np.percentile(a,95),
                                        over_budget=int((a>gap*20).sum()),max_ms=a.max())
                    tables.append(dict(**base,**{k:v.mean()for k,v in costs.items()},**report(times)))
                    for i,s in enumerate(SEEDS):
                        seeds.append(dict(**base,seed=s,**{k:v[i].mean()for k,v in costs.items()},**report(times[i])))
                        for t0,w in enumerate(first[i]):
                            when.append(dict(**base,seed=s,first=t0,histories=w))
                    for k in METRICS:
                        tails.append(dict(**base,field=k,**contrast(costs[k].mean(0))))
        for gap in GAPS:
            def test(a,b,condition,mult):
                for k in PRIMARY:
                    z=results[a[0],gap,a[1]][k]-results[b[0],gap,b[1]][k]
                    if k in ('failed','harm'):z=-z
                    tests.append(dict(root=tag,gap=gap,change=condition,first='_'.join(a),second='_'.join(b),
                            metric=k,family=mult,direction=int((z.mean(1)>0).all()),**contrast(z.mean(0),mult)))
            for m in NAMES:
                test((m,'project'),(m,'stale'),'advance',240)
                test((m,'fresh'),(m,'project'),'arrival',1)
            test(('composed','project'),('full','project'),'transition',120)
    assert sum(x['family']==240 for x in tests)==240
    assert sum(x['family']==120 for x in tests)==120
    assert sum(x['histories']for x in when)==73728
    summarize(OUT/'report',dict(two_rate=tables,contrasts=tests,seeds=seeds,when=when,tails=tails))


if __name__=='__main__':
    evaluate()
