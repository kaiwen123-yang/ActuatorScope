"""Equal-budget C15 closed-loop contrasts and verified physical target responses."""
import numpy as np
from base37 import SEEDS,get,sha,load
from comparison37 import summarize,contrast
from joint_table37 import METRICS,COUNTS
from burden_loop37 import names,TEST,METHODS,RULES,OUT,T

FIELDS=('gain_mrad','qualified','any_failed','harm')


def run():
    tables=[];seeds=[];effects=[];tails=[]
    for tag in TEST:
        baseline=None
        for rule in RULES:
            panel={}
            for name in METHODS:
                bank=[]
                for seed in SEEDS:
                    f,s,p=names(tag,name,seed,rule)
                    stamp=get(p)
                    assert sha(f)==stamp['trace'] and sha(s)==stamp['score']
                    assert stamp['base']==sha(OUT/f'dev_{tag}.npz')
                    x=load(s)
                    if baseline is None:baseline=x['reference']
                    np.testing.assert_array_equal(x['reference'],baseline)
                    assert x['first_hist'].sum()==512
                    row={k:x[k]for k in (*COUNTS,'qualified')}
                    row.update({key:x['delta'][:,i]for i,key in enumerate(METRICS)})
                    seeds.append(dict(root=tag,method=name,rule=rule,seed=seed,parents=256,seconds=stamp['seconds'],
                                      **{k:v.mean()for k,v in row.items()}))
                    bank.append(row)
                panel[name]=values={k:np.stack([x[k]for x in bank])for k in bank[0]}
                base=baseline[:,0].mean()
                meta=dict(root=tag,rule=rule,method=name)
                tables.append(dict(**meta,parents=256,dev=base,actual=base-values['gain_mrad'].mean(),
                        affected=int(values['any_failed'].any(0).sum()),**{k:v.mean()for k,v in values.items()}))
                for key in (*METRICS,'qualified'):
                    tails.append(dict(**meta,metric=key,**contrast(values[key].mean(0))))
            for other in METHODS:
                if other=='paired':continue
                for key in FIELDS:
                    gap=panel['paired'][key]-panel[other][key]
                    if key in ('any_failed','harm'):
                        gap=-gap
                    effects.append(dict(root=tag,rule=rule,other=other,field=key,
                       seeds_positive=int((gap.mean(1)>0).sum()),**contrast(gap.mean(0),256)))
    assert len(effects)==256 and len(tables)==72 and len(seeds)==216
    summarize(OUT/'report',dict(loop=tables,primary=effects,seed=seeds,tails=tails))


if __name__=='__main__':
    run()
