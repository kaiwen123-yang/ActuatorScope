"""Report physically executed matched comparisons. A positive change is always favorable."""
import sys
import numpy as np
from base37 import get,sha,load
from comparison37 import summarize,contrast
from fresh_control37 import OUT,METHODS,MAIN,STUDY,rules,data,files
from joint_table37 import METRICS,COUNTS,PRIMARY


def retrieve(name,seed,rule,tag):
    raw,f,stamp=files(name,seed,rule,tag)
    mark=get(stamp)
    assert mark['summary']==sha(f) and mark['trace']==sha(raw)
    assert mark['base']==sha(OUT/f'dev_{tag}.npz') and mark['observer']==sha(data.paths(tag)[2])
    value=load(f)
    assert len(value['delta'])==mark['parents']==512
    assert value['first_hist'].sum()==1024
    return value,mark['seconds']


def comparisons():
    pairs=[]
    for rule in ('shape','retain_dense'):
        for b in ('port','direct','gru37','equal','portclosed','gruclosed'):
            pairs.append(('moment',rule,b,rule))
        for b in ('full','moment'):
            pairs.append(('composed',rule,b,rule))
    for a in ('port','full','moment','composed'):
        pairs.append((a,'retain_dense',a,'restart_dense'))
    assert len(pairs)==20
    return pairs


def compute():
    groups=[];seeds=[];tests=[];tail=[];timing=[]
    for tag in data.P2:
        rows={}
        check=None
        for name in (*MAIN,*STUDY):
            batch=METHODS[name]
            for rule in rules(name):
                r=[retrieve(name,seed,rule,tag)for seed in batch]
                main=dict(root=tag,method=name,rule=rule,parents=512)
                v=[x[0]for x in r]
                for x in v:
                    if check is None:
                        check=x['reference']
                    np.testing.assert_array_equal(check,x['reference'])
                base=check[:,0].mean()
                mat={key:np.stack([x['delta'][:,j]for x in v])for j,key in enumerate(METRICS)}
                mat.update({key:np.stack([x[key]for x in v])for key in COUNTS})
                rows[name,rule]=mat
                for j,seed in enumerate(batch):
                    seeds.append(dict(**main,seed=seed,seconds=r[j][1],**{k:z[j].mean()for k,z in mat.items()}))
                    for step,count in enumerate(v[j]['first_hist']):
                        timing.append(dict(**main,seed=seed,first=step,histories=count))
                averages={key:float(z.mean())for key,z in mat.items()}
                groups.append(dict(**main,seeds=len(batch),dev=base,actual=base-averages['gain_mrad'],
                  affected=int(mat['any_failed'].any(0).sum()),**averages))
                for key in (*METRICS,):
                    a=mat[key].mean(0)
                    tail.append(dict(**main,metric=key,worst_parent=int(a.argmin()),**contrast(a)))
        for a,x,b,y in comparisons():
            for key in PRIMARY:
                diff=rows[a,x][key]-rows[b,y][key]
                if key in ('any_failed','harm'):
                    diff=-diff
                tests.append(dict(root=tag,first=a,rule_a=x,second=b,rule_b=y,metric=key,
                            favorable_pairs=int((diff.mean(1)>0).sum()),**contrast(diff.mean(0),1200)))
    assert len(seeds)==588 and len(tests)==1200 and sum(v['histories']for v in timing)==602112
    summarize(OUT/'report',dict(control=groups,seeds=seeds,primary=tests,tails=tail,timing=timing))


if __name__=='__main__':
    compute()
