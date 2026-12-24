"""Post hoc B4 decision substitution and sensitivity of the 48 tests.
This script cannot put oracle quantities into any model, prediction or controller.
"""
import numpy as np
from base37 import D,TOP,SEEDS,pair,get,sha,load,metrics,delta
from comparison37 import contrast
from table37 import csvfile
from query_eval37 import Q,TEST,RULES,read

DEST=TOP/'experiments/r37'


def verified(p):
    return get(p.with_suffix('.json'))['sha']==sha(p)


def choose(gain,valid):
    scores=np.where(valid&(gain>.01),gain,-np.inf)
    scores[:,0]=0.
    return scores.argmax(1)


def block(tag,seed):
    p=Q/'teachers'/f'{tag}.npz'
    q=Q/'estimate'/f'{tag}.npz'
    assert verified(p)and verified(q)
    doc=load(p,'dev','dense')
    ref=load(q,'ref')['ref'].astype('d')
    truth=doc['dev'].astype('d')
    u=truth[:,:,0,0]
    actual=delta(metrics(truth[...,4:7],ref[:,None,:10]))
    g=actual[...,0]
    dense=doc['dense']
    valid=(actual[...,1:]<=1.e-7).all(-1)&(dense-dense[:,:1]<=1.e-7).all(-1)
    oracle=choose(g,valid)
    idx=np.arange(len(g))
    good=g[idx,oracle]
    current={}
    for m in RULES:
        f=Q/'pred'/f'{m}_{seed}_{tag}.npz'
        rec=get(f.with_suffix('.json'))
        assert rec['prediction']==sha(f) and rec['input']==sha(q)
        z=load(f,'action','price')
        pred=delta(z['price'])
        expected=pred[...,0]
        allowed=(pred[...,1:]<=1.e-7).all(-1)
        original=choose(expected,allowed)
        np.testing.assert_array_equal(original,z['action'])
        order=choose(g,allowed)
        mask=choose(expected,valid)
        def clean(selection):
            return np.where(valid[idx,selection],g[idx,selection],0.)
        score=read(m,tag)
        recorded=SEEDS.index(seed)
        np.testing.assert_allclose(pair(clean(original)),score['safe_gain'][recorded],atol=1.e-10)
        np.testing.assert_allclose(pair(g[idx,original]),score['gain'][recorded],atol=1.e-10)
        current[m]=dict(command=u[idx,original],gain=g[idx,original],clean=clean(original),best=good,
                  true_rank=clean(order),true_mask=clean(mask),
                  edited=(abs(u[idx,original]-u[:,0])>1.e-7).astype(float),
                  blocked=((good>.01)&~allowed[idx,oracle]).astype(float),
                  harm=(g[idx,original]<-1.e-7).astype(float),
                  violated=(~valid[idx,original]).astype(float),possible=(good>.01).astype(float))
    for m,v in current.items():
        different=abs(current['full']['command']-v['command'])>1.e-7
        change=current['full']['gain']-v['gain']
        v.update(different=different.astype(float),plus=np.maximum(change,0.),minus=np.maximum(-change,0.),
           wins=(change>1.e-7).astype(float),losses=(change<-1.e-7).astype(float))
    return {m:{k:pair(x)for k,x in fields.items()if k!='command'}for m,fields in current.items()}


def main():
    summary=[];sensitivity=[]
    for group,tags in [('ordinary',TEST[:8]),('heavy',TEST[8:])]:
        arrays=[block(tag,s)for tag in tags for s in SEEDS]
        for m in RULES:
            fields={k:np.stack([a[m][k] for a in arrays]).mean()for k in arrays[0][m]}
            summary.append(dict(group=group,model=m,parents=2048,**fields))
            if m=='full':continue
            for field in ('effect','q600','gain','failed'):
                x=np.concatenate([read('full',tag)[field]-read(m,tag)[field]for tag in tags],axis=1)
                if field!='gain':
                    x=-x
                kept=x[:,16:]if group=='ordinary'else x
                sensitivity.append(dict(group=group,other=m,field=field,**contrast(kept.mean(0),48)))
    assert len(sensitivity)==48 and len(summary)==14
    csvfile(DEST/'query_switch.csv',summary)
    csvfile(DEST/'query_sensitivity.csv',sensitivity)
    for file in ['query_switch.csv','query_sensitivity.csv']:
        f=DEST/file
        f.write_text(f.read_text())
    print('positive sensitivity tests',sum(v['lower']>0 for v in sensitivity))


if __name__=='__main__':
    main()
