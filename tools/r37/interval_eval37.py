"""Development comparisons of sampled, phase-aware, and simultaneous constraints."""
import sys
import numpy as np
from base37 import D,load,sha,get
from interval_loop37 import path,R
from task37 import TEST
from comparison37 import values,summarize,contrast,SEED_BANK,COST,EXTRA


def collect(tag,name,rule):
    rows=[]
    for seed in SEED_BANK[name]:
        f=path(tag,name,seed,rule)
        assert sha(f)==get(f.with_suffix('.json'))['data']
        vals=load(f,'delta','issued','actual_first','improved_clean','task_failed','overall_failed',
                  'dense_failed','any_failed','harm')
        rows.append(vals)
    return {k:np.stack([d[k] for d in rows]) for k in rows[0]}


def evaluate(stage):
    rows=[];tests=[];seed_rows=[]
    methods=['cloud','equal'] if stage=='old' else ['cloud','equal','port','gru37']
    for tag in TEST:
        for m in methods:
            ref=values(tag,m,'shape')
            for rule in ('sample','mid','phase','both'):
                v=ref if rule=='sample' else collect(tag,m,rule)
                metrics=('issued','actual_first','improved_clean','task_failed','overall_failed','dense_failed','any_failed','harm')
                for i,s in enumerate(SEED_BANK[m]):
                    seed_rows.append(dict(tag=tag,name=m,rule=rule,seed=s,n=v['delta'].shape[1],
                                          **dict(zip((*COST,*EXTRA),v['delta'][i].mean(0))),
                                          **{k:v[k][i].mean()for k in metrics}))
                d=v['delta'].mean(0)
                rows.append(dict(tag=tag,name=m,rule=rule,n=len(d),seeds=len(v['delta']),
                    **dict(zip((*COST,*EXTRA),d.mean(0))),**{k:v[k].mean()for k in metrics},
                    ever_harm=int(v['harm'].any(0).sum()),ever_breach=int(v['any_failed'].any(0).sum())))
                if rule=='sample':
                    continue
                for key in ('gain','dense_gain','dense_failed','any_failed','harm','improved_clean','issued'):
                    if key in ('gain','dense_gain'):
                        y=(v['delta']-ref['delta'])[...,0 if key=='gain' else 9]
                    else:
                        y=v[key]-ref[key]
                        if key in ('dense_failed','any_failed','harm'):
                            y=-y
                    primary=(rule=='both' and key in ('gain','dense_failed','any_failed','improved_clean'))
                    tests.append(dict(tag=tag,name=m,rule=rule,metric=key,primary=int(primary),
                                      **contrast(y.mean(0),80 if primary else 1)))
    if stage=='all':
        assert sum(x['primary']for x in tests)==80
    summarize(R/('report_'+stage),dict(interval=rows,interval_tests=tests,interval_seeds=seed_rows))


if __name__=='__main__':
    evaluate(sys.argv[1])
