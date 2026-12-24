"""Paired assessments of B and C. Every training seed remains nested under its parent."""
import sys
import numpy as np
from base37 import D,SEEDS,sha,get,load
from comparison37 import contrast,summarize,COST,EXTRA
import task37 as task
import joint_loop37 as run
import suffix_replay37 as replay

METHODS={'cloud':[0],'port':SEEDS,'gru37':SEEDS,'equal':[5011,5012,5013],
         'full':SEEDS,'mass':SEEDS,'state':SEEDS,'unpaired':SEEDS}
RULES=run.joint.RULES
METRICS=(*COST,*EXTRA)
PRIMARY=(*COST,*EXTRA[1:],'any_failed','harm')
COUNTS=('actual_first','actual_any','issued','postponed','planned','task_failed',
        'overall_failed','dense_failed','any_failed','harm','improved_clean','peak_increase')
SEQ=('edit','altered','early','late','switched','switched_later','changed_vs_dev','negative_q',
     'sample','dense','wrong','model_error','mean_accepted','mean_actual','bad_replan',
     'old_harm','does_not_recover','wrong_cost')


def unpack(name,seed,rule,tag):
    f=run.scores_path(name,seed,rule,tag)
    stamp=get(f.with_suffix('.json'))
    source=run.raw_path(name,seed,rule,tag)
    assert (stamp['score'],stamp['trajectory'])==(sha(f),sha(source))
    a=load(f)
    if rule!='shape':
        pi=get(replay.ROOT/f'{name}_{seed}_{rule}.json')['data'][tag]
        assert (pi['score'],pi['trajectory'])==(stamp['score'],stamp['trajectory'])
        g=replay.ROOT/f.name
        assert sha(g)==pi['sha']
        extra=load(g)
        np.testing.assert_allclose(a['delta'],extra['total'],atol=2.e-11,rtol=0.)
    else:
        extra=None
    return a,extra,stamp['seconds']


def comparison(sets):
    tests=[]
    for m in sets:
        if m in ('port','full'):
            for suffix in ('','_dense'):
                tests.append(((m,'retain'+suffix),(m,'restart'+suffix)))
    if 'full' in sets:
        for m in ('port','gru37','equal'):
            tests.append((('full','retain_dense'),(m,'retain_dense')))
    return tests


def evaluate(stage):
    methods=list(METHODS) if stage=='all' else ['cloud','port','gru37','equal','full']
    aggregate=[];seeds=[];steps=[];changes=[];contrasts=[];tail=[]
    for tag in task.TEST:
        panel={}
        for m in methods:
            settings=RULES if m not in ('mass','state','unpaired')else ('retain_dense',)
            if m=='full':
                settings=(*settings,'shape')
            for rule in settings:
                v=[unpack(m,s,rule,tag)for s in METHODS[m]]
                raw=[x[0]for x in v]
                n=len(raw[0]['delta'])
                assert n==256
                meta=dict(task=tag,model=m,rule=rule,parents=n)
                data={name:np.stack([x['delta'][:,j]for x in raw])for j,name in enumerate(METRICS)}
                data.update({name:np.stack([x[name]for x in raw])for name in COUNTS})
                for i,s in enumerate(METHODS[m]):
                    seeds.append(dict(**meta,seed=s,seconds=v[i][2],
                                      **{k:value[i].mean()for k,value in data.items()}))
                supports=data['any_failed'].any(0).sum()
                aggregate.append(dict(**meta,seeds=len(v),affected=int(supports),
                         **{k:value.mean()for k,value in data.items()}))
                panel[m,rule]={k:value if k not in ('harm','any_failed')else -value for k,value in data.items()}
                for k in ('gain_mrad','dense_gain','ip','ir','tp','tr','dense_ip','dense_ir','dense_tp','dense_tr'):
                    tail.append(dict(**meta,field=k,**contrast(data[k].mean(0))))
                if rule=='shape':
                    continue
                z=[x[1]for x in v]
                rates={k:np.stack([x[k]for x in z]).mean(0)for k in SEQ}
                split={k:np.stack([x[k]for x in z]).mean(0)for k in ('actual','drop','proposed')}
                np.testing.assert_allclose(split['actual'].sum(1),np.stack([a['delta']for a in raw]).mean(0),
                                          atol=2.e-11,rtol=0.)
                for j,k in enumerate(METRICS):
                    changes.append(dict(**meta,field=k,**{key:values[:,:,j].sum(1).mean()
                                                            for key,values in split.items()}))
                for i in range(task.TOTAL):
                    steps.append(dict(**meta,step=i+1,**{k:x[:,i].mean()for k,x in rates.items()},
                             **{k:x[:,i,0].mean()for k,x in split.items()}))
        for first,second in comparison(methods):
            for k in PRIMARY:
                diff=panel[first][k]-panel[second][k]
                contrasts.append(dict(task=tag,field=k,a='_'.join(first),b='_'.join(second),
                   positive_seeds=int((diff.mean(1)>0).sum()),**contrast(diff.mean(0),525)))
    assert len(contrasts)==525
    # Keep a separate time-resolved table with only group averages.
    summarize(run.ROOT/('report_'+stage),dict(joint_control=aggregate,joint_seeds=seeds,
       joint_primary=contrasts,joint_tails=tail,joint_changes=changes,joint_steps=steps))


if __name__=='__main__':
    evaluate(sys.argv[1])
