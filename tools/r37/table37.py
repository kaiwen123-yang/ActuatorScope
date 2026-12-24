"""Parent-paired development comparisons. Do not resample frames or training repetitions."""
import csv
import sys
from functools import lru_cache
import numpy as np
from scipy.stats import t

from base37 import D, TOP, SEEDS, get, load, sha, write
from draw37 import P1, P2

LEGACY={'anchor':[0],'map':[0],'pooled':[0],'cloud':[0],
        'joint':[5011,5012,5013],'equal':[5011,5012,5013],'gru':[5011,5012,5013]}
PRIMARY=('port','gru37','direct37')
STRESSES=['idle','post','long']
METRICS=['q','effect','interaction','original','i','shaft','drive']
P2ITEMS=['q50','track_mrad','command50','controller_regret','controller_wrong',
         'selected_fraction','selected_gain','selected_breach','selected_dense_breach',
         'return_overshoot','dense_sample_flips','i_peak_A','i_rms_A','shaft_peak_Nm','shaft_rms_Nm']


def csvfile(f,rows):
    with f.open('w',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def methods(kind):
    if kind=='old':
        return LEGACY.copy()
    new={v['args'][1]:SEEDS for v in get(TOP/'experiments/r37/wave7.json').values()}
    if kind=='primary':
        return {**LEGACY,**{k:new[k] for k in PRIMARY}}
    return {**LEGACY,**new}


@lru_cache(None)
def datasets(method,tag):
    rows=[]
    for seed in LEGACY.get(method,SEEDS):
        name=method+'_'+str(seed)
        path=D/'results'/name
        meta=get(path/'scored.json')
        f=path/(tag+'.npz')
        assert meta['files'][tag]==sha(f)
        assert meta['locked']==sha(D/'meta'/('locked_'+name+'.json'))
        z=load(f)
        rows.append(z)
    return {k:np.stack([r[k]for r in rows])for k in rows[0]}


def tests(method,phase):
    if phase=='P1':
        rivals=['gru37','direct37','anchor','pooled']
        tasks=[(tag,k) for tag in P1 for k in ('effect','q')]
        tasks.extend((k,'interaction')for k in STRESSES)
    else:
        rivals=['gru37','direct37','anchor','pooled','cloud']
        tasks=[(tag,k) for tag in P2 for k in ('q50','track_mrad')]
    ntests=len(rivals)*len(tasks)
    for tag,k in tasks:
        main=datasets(method,tag)[k]
        for rival in rivals:
            base=datasets(rival,tag)[k]
            d=base-main
            val=d.mean(0)
            n=len(val)
            low=val.mean()-t.isf(.025/ntests,n-1)*val.std(ddof=1)/np.sqrt(n)
            yield dict(stage=phase,model=method,other=rival,group=tag,metric=k,n=n,
                       average=main.mean(),reference=base.mean(),gain=val.mean(),
                       lower=low,positive=int(low>0),mean_better=int(val.mean()>0),
                       seeds_all=int((d.mean(1)>0).all()),parents_improved=int((val>0).sum()),
                       worst_change=val.min(),family=ntests)


def summarize(stage):
    dest=D/'results'/('report_'+stage)
    dest.mkdir(exist_ok=True)
    names=methods(stage)
    rows=[];lawrows=[];seeds=[];examples=[]
    labels=['P','PD','PIaw','limited']
    for tag in P1+P2:
        for m in names:
            data=datasets(m,tag)
            for k,x in data.items():
                if k.startswith('law_'):
                    v=x.mean(0)
                    for j,law in enumerate(labels):
                        lawrows.append(dict(model=m,root=tag,law=law,metric=k[4:],parents=len(v),
                                            mean=v[:,j].mean(),p95=np.percentile(v[:,j],95)))
                    continue
                z=x.mean(0)
                n=len(z)
                assert x.shape==(len(names[m]),n)
                num=int(np.ceil(.05*n))
                rows.append(dict(model=m,root=tag,metric=k,parents=n,seeds=len(x),mean=z.mean(),
                                 median=np.median(z),upper5=np.sort(z)[-num:].mean(),
                                 lower5=np.sort(z)[:num].mean(),maximum=z.max(),minimum=z.min()))
                for seed,value in zip(names[m],x):
                    seeds.append(dict(model=m,root=tag,seed=seed,metric=k,n=n,mean=value.mean()))
                if k in ('effect','q50','track_mrad','controller_regret'):
                    for i in np.argsort(-z)[:3]:
                        examples.append(dict(model=m,root=tag,metric=k,parent=int(i),value=z[i]))
    verdict={}
    if stage!='old':
        alltests=[]
        for phase in ['P1','P2']:
            table=list(tests('port',phase))
            alltests.extend(table)
            verdict[phase]={k:sum(r[k] for r in table)for k in ('positive','mean_better','seeds_all')}
            verdict[phase]['comparisons']=len(table)
        csvfile(dest/'paired.csv',alltests)
    for name,table in [('metrics',rows),('controllers',lawrows),('seeds',seeds),('tails',examples)]:
        csvfile(dest/(name+'.csv'),table)
    overview={m:{tag:{r['metric']:float(r['mean']) for r in rows if
                            r['model']==m and r['root']==tag and
                            r['metric'] in (METRICS if tag in P1 else P2ITEMS)}
                 for tag in P1+P2} for m in names}
    write(dest/'overview.json',dict(by_model=overview,tests=verdict))
    write(dest/'summary.json',dict(stage=stage,tables={p.name:sha(p)for p in dest.iterdir()
                                         if p.suffix in ('.json','.csv') and p.name!='summary.json'}))
    print(stage,len(names),'models',len(rows),len(lawrows),'P1/P2',verdict)


if __name__=='__main__':
    summarize(sys.argv[1])
