"""Cross the learned model with the controller at matched control rights on new roots."""
import sys
from functools import lru_cache
import numpy as np
from base37 import D, SEEDS, load, sha, get, write
from comparison37 import contrast,summarize,COST,EXTRA
from transfer37 import TAGS,ROOT,task,forecast_score,costs

PANEL={'anchor':[0],'cloud':[0],'equal':[5011,5012,5013],'port':SEEDS,'gru37':SEEDS}
CONTRASTS=(('port_closed','port_open'),('port_closed','port_old'),
           ('gru37_closed','gru37_open'),('port_closed','gru37_closed'))


def read(name,seed,ver,rule,k):
    p=ROOT/'decisions'/f'{name}_{seed}_{ver}_{rule}'/(k+'.npz')
    rec=get(p.with_suffix('.json'))
    assert sha(p)==rec['sha'] and sha(task.ROOT/(k+'.json'))==rec['inputs']
    return load(p)


def execute(stage):
    trials={}
    motion=[]
    action=[]
    tails=[]
    changes=[]
    per_seed=[]
    for k in TAGS:
        f,g=task.files(k)
        target=load(f,'ref')['ref'][:,:task.TOTAL]
        initial=load(g,'past')['past']
        reference=read('anchor',0,'old','dev',k)
        for name,seeds in PANEL.items():
            if stage=='legacy' and name in ('port','gru37'):
                continue
            versions=['old']
            if name in ('port','gru37') and stage=='all':
                versions+=['closed','open','actiononly','nocredit']
            for v in versions:
                model=name+'_'+v
                pred=[forecast_score(name,s,v,k) for s in seeds]
                p={key:np.stack([a[key]for a in pred]).mean(0)for key in pred[0]}
                moves=dict(task=k,model=model,parents=len(p['q600']),seeds=len(seeds),
                           motion=p['q600'].mean(),command=p['command'].mean(),
                           regret=p['regret'].mean(),**dict(zip(COST[:5],p['bill'].mean(0))))
                moves['tracking_abs_error']=moves.pop('gain_mrad')
                motion.append(moves)
                trials[k,model,'motion']=np.column_stack([p['q600'],p['bill'][:,0]])
                for rule in ('shape','pulse') if v in ('old','closed','open') else ('shape',):
                    trial=[costs.compare(read(name,s,v,rule,k),reference,target,initial)for s in seeds]
                    matrix=np.stack([row['delta'] for row in trial])
                    d=matrix.mean(0)
                    trials[k,model,rule]=d
                    prop=('issued','planned','postponed','actual_first','actual_any','any_failed',
                          'harm','dense_failed','improved_clean')
                    observed=np.stack([row['any_failed'] for row in trial])
                    action.append(dict(task=k,model=model,rule=rule,parents=len(d),seeds=len(seeds),
                        **dict(zip((*COST,*EXTRA),d.mean(0))),
                        **{col:np.mean([r[col].mean()for r in trial])for col in prop},
                        failures_union=int(observed.any(0).sum()),worst5=contrast(d[:,0])['worst5']))
                    for s,row in zip(seeds,trial):
                        per_seed.append(dict(task=k,model=model,rule=rule,seed=s,parents=len(d),
                            **dict(zip((*COST,*EXTRA),row['delta'].mean(0))),
                            **{col:row[col].mean()for col in prop}))
                    for col in [0,1,3,10,12]:
                        for idx in d[:,col].argsort()[:2]:
                            tails.append(dict(task=k,model=model,rule=rule,parent=int(idx),
                                              field=(*COST,*EXTRA)[col],delta=d[idx,col]))
        if stage=='all':
            for left,right in CONTRASTS:
                err=trials[k,right,'motion']-trials[k,left,'motion']
                gain=trials[k,left,'shape']-trials[k,right,'shape']
                vals=np.column_stack([err,gain[:,:9]])
                for z,item in enumerate(('error_q600','error_track',*COST)):
                    changes.append(dict(task=k,method=left,reference=right,metric=item,
                                        **contrast(vals[:,z],176)))
    tables=dict(transfer_motion=motion,transfer_action=action,transfer_seeds=per_seed,transfer_tails=tails)
    if stage=='all':
        assert len(changes)==176
        tables['transfer_tests']=changes
    summarize(D/'results'/('transfer_'+stage),tables)


if __name__=='__main__':
    execute(sys.argv[1])
