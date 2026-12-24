"""Decision value, information decomposition, and paired B-by-controller interaction."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

from base37 import D,TOP,SEEDS,get,write,load,sha
from table37 import csvfile
from task37 import TEST
from draw37 import OTHER
from information37 import POST
from functools import lru_cache

IROOT=D/'information'/'scores'
CROOT=D/'control'/'scores'
SEED_BANK={'anchor':[0],'cloud':[0],'equal':[5011,5012,5013],'port':SEEDS,'gru37':SEEDS}
VALUE_FIELDS=('trigger','read','wait_read','net_information','mechanical','different_command',
              'sample_breach','dense_breach','harm','expected_information')
COST=('gain_mrad','ip','ir','tp','tr','all_ip','all_ir','all_tp','all_tr')
EXTRA=('dense_gain','dense_ip','dense_ir','dense_tp','dense_tr')


def contrast(d,adjust=1):
    d=np.asarray(d,'d')
    n=d.shape[0]
    half=t.isf(.025/adjust,n-1)*d.std(ddof=1)/np.sqrt(n)
    return dict(n=n,mean=float(d.mean()),lower=float(d.mean()-half),upper=float(d.mean()+half),
                positive=int((d>0).sum()),negative=int((d<0).sum()),min=float(d.min()),
                worst5=float(np.sort(d)[:int(np.ceil(.05*n))].mean()))


def summarize(folder,tables):
    folder.mkdir(exist_ok=True,parents=True)
    doc={}
    for k,rows in tables.items():
        file=folder/(k+'.csv')
        csvfile(file,rows)
        doc[k]=dict(sha=sha(file),rows=len(rows))
    write(folder/'summary.json',doc)
    print(doc,flush=True)


def active(stage):
    methods=['cloud','equal'] if stage=='old' else ['cloud','equal','gru37','port']
    rows=[];curve=[];tests=[];stats=[]
    for tag in OTHER:
        for m in methods:
            parts=[]
            for seed in SEED_BANK[m]:
                f=IROOT/f'{m}_{seed}_{tag}.npz'
                meta=get(IROOT/f'{m}_{seed}_{OTHER[0]}.json')
                assert meta['sha'][tag]==sha(f)
                parts.append(load(f))
            for k in POST:
                mean=lambda suffix:np.stack([a[k+'_'+suffix]for a in parts]).mean(0)
                gain=mean('gain')
                fields=mean('fields')
                n=len(gain)
                assert n==512
                np.testing.assert_allclose(gain[:,0],fields[:,3]+fields[:,4],atol=1e-9)
                fail=np.stack([a[k+'_joint_fail'] for a in parts])
                rows.append(dict(model=m,tag=tag,policy=k,parents=n,seeds=len(parts),
                                 **dict(zip(COST,gain.mean(0))),**dict(zip(VALUE_FIELDS,fields.mean(0))),
                                 affected=int(fail.any(0).sum()),fail_per_seed='|'.join(map(str,fail.sum(1)))))
                c=mean('time')
                for j,num in enumerate([0,1,2,5]):
                    curve.append(dict(tag=tag,model=m,policy=k,packets=num,**contrast(c[:,j])))
                for seed,raw in zip(SEED_BANK[m],parts):
                    stats.append(dict(model=m,tag=tag,policy=k,seed=seed,
                                      **dict(zip(COST,raw[k+'_gain'].mean(0))),
                                      **dict(zip(VALUE_FIELDS,raw[k+'_fields'].mean(0)))))
            if m=='port':
                a=np.stack([p['active_fields'][:,3]for p in parts]).mean(0)
                g=np.stack([p['active_gain'][:,0]for p in parts]).mean(0)
                contacts={'net_information':a,'whole_gain':g}
                for rival in ('entropy','fixed'):
                    d=np.stack([p[rival+'_fields'][:,3]for p in parts]).mean(0)
                    contacts['net_vs_'+rival]=a-d
                for item,d in contacts.items():
                    tests.append(dict(tag=tag,contrast=item,**contrast(d,16)))
    tables=dict(active=rows,availability=curve,active_seeds=stats)
    if tests:
        assert len(tests)==16
        tables['active_tests']=tests
    summarize(D/'results'/('information_'+stage),tables)


@lru_cache(None)
def values(tag,m,kind):
    arr=[]
    for seed in SEED_BANK[m]:
        f=CROOT/f'{tag}_{m}_{seed}_{kind}.npz'
        sets='pulse_shape_brake' if kind in ('pulse','shape') else (
            'worst_payload' if kind=='worst' else 'grid_tracking_payload')
        assert sha(f)==get(CROOT/f'{m}_{seed}_{sets}.json')['sha'][tag+'_'+kind]
        arr.append(load(f))
    return {k:np.stack([x[k]for x in arr])for k in arr[0]}


def control(stage):
    methods=['anchor','cloud','equal'] if stage=='old' else list(SEED_BANK)
    rows=[];effects=[];stats=[];cases=[]
    props=('planned','issued','postponed','actual_first','actual_any','harm','task_failed',
           'overall_failed','dense_failed','any_failed','improved_clean','guard_breach')
    for tag in TEST:
        for m in methods:
            kinds=['pulse','shape']
            if tag in ('payload','reversal','shock'):
                kinds+=['grid','tracking']
                if m in ('cloud','port'):
                    kinds+=['worst']
            for kind in kinds:
                q=values(tag,m,kind)
                d=q['delta'].mean(0)
                assert d.shape==(256,14)
                row=dict(root=tag,model=m,rule=kind,parents=len(d),seeds=len(SEED_BANK[m]),
                         actual=q['measure'][:,:,0].mean(),base=q['reference'][:,:,0].mean(),
                         **dict(zip((*COST,*EXTRA),d.mean(0))),**{k:q[k].mean()for k in props},
                         unique_failed=int((q['any_failed']>0).any(0).sum()),
                         first_delay='|'.join(map(str,q['first_hist'].sum(0))))
                rows.append(row)
                for i,s in enumerate(SEED_BANK[m]):
                    stats.append(dict(root=tag,model=m,rule=kind,seed=s,parents=len(d),
                                      **dict(zip((*COST,*EXTRA),q['delta'][i].mean(0))),
                                      **{k:q[k][i].mean()for k in props}))
                for col in [0,1,3,10,12]:
                    for index in d[:,col].argsort()[:3]:
                        cases.append(dict(root=tag,model=m,rule=kind,metric=(*COST,*EXTRA)[col],
                                          parent=int(index),delta=d[index,col]))
        comparisons={}
        for m in methods:
            for kind in ('shape','pulse'):
                comparisons[m+'_'+kind+'_vs_dev']=values(tag,m,kind)['delta'].mean(0)
            comparisons[m+'_shape_vs_pulse']=values(tag,m,'shape')['delta'].mean(0)-values(tag,m,'pulse')['delta'].mean(0)
        if stage=='full':
            for rival in ['anchor','cloud','equal','gru37']:
                for kind in ('shape','pulse'):
                    comparisons[kind+'_port_vs_'+rival]=values(tag,'port',kind)['delta'].mean(0)-values(tag,rival,kind)['delta'].mean(0)
                comparisons['interaction_vs_'+rival]=(comparisons['shape_port_vs_'+rival]-
                                                       comparisons['pulse_port_vs_'+rival])
        for direction,mat in comparisons.items():
            for i,label in enumerate((*COST,*EXTRA)):
                effects.append(dict(root=tag,contrast=direction,metric=label,**contrast(mat[:,i])))
    summarize(D/'results'/('control_'+stage),
              dict(control=rows,control_seeds=stats,contrasts=effects,cases=cases))


if __name__=='__main__':
    {'active':active,'control':control}[sys.argv[1]](sys.argv[2])
