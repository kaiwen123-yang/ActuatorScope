"""How much error is shared by the two histories, and what does a zero contrast do?"""
import sys
import numpy as np
from base37 import D,TOP,SEEDS,sha,load,get,rms,pair
from draw37 import P1,P2,basic_paths
from comparison37 import summarize,contrast
from table37 import methods


def split(pred,actual):
    # Each history is evaluated first, independent of plan and law counts.
    a,b=pred[::2],pred[1::2]
    x,y=actual[::2],actual[1::2]
    error=pred-actual
    e=(a-x+b-y)/2
    g=b-a
    u=y-x
    reduce=lambda v:v.mean(tuple(range(1,v.ndim)))
    total=pair(reduce(error**2))
    shared=reduce(e**2)
    separate=.25*reduce((g-u)**2)
    np.testing.assert_allclose(total,shared+separate,rtol=1.e-11,atol=1.e-11)
    return dict(total=total,common=shared,difference=separate,
            zero=reduce(u**2)**.5,interaction=reduce((g-u)**2)**.5,
            predicted=reduce(g**2)**.5,product=reduce(u*g),
            target_energy=reduce(u**2),prediction_energy=reduce(g**2))


def extract(label,seed,tag):
    path=D/'forecasts'/f'{label}_{seed}'/f'{tag}.npz'
    meta=get(D/'meta'/f'locked_{label}_{seed}.json')
    assert sha(path)==meta['files'][tag]
    if tag in P1:
        path2=basic_paths(tag)[1]
        assert sha(path2)==get(D/'meta'/f'{tag}.raw.json')['teacher']
        y=load(path,'wave')['wave'][...,3].astype('d')*1000.
        z=load(path2,'truth')['truth'][...,3].astype('d')*1000.
        x=split(y,z)
        b=split(y[:,1:]-y[:,:1],z[:,1:]-z[:,:1])
        return dict(position=x,action=b)
    seq=load(path,'sequence','mass')
    f=D/'p2'/f'{tag}.npz'
    assert sha(f)==get(f.with_suffix('.json'))['sha']
    z=load(f,'sequence')['sequence'][...,4]*1000.
    y=(seq['sequence'][...,4].astype('d')*seq['mass'].astype('d')[:,None,:,None]).sum(2)*1000.
    if tag=='future':
        np.testing.assert_allclose(y[::2],y[1::2],rtol=5.e-5,atol=5.e-4)
    return dict(feedback=split(y,z))


def run(stage):
    rows=[];tests=[]
    for tag in [*P1,*P2]:
        for label,optimizers in methods(stage).items():
            items=[extract(label,seed,tag)for seed in optimizers]
            for kind in items[0]:
                v={k:np.stack([x[kind][k]for x in items]).mean(0)for k in items[0][kind]}
                avg={k:f.mean()for k,f in v.items()}
                n=len(v['zero'])
                denom=np.sqrt(avg['target_energy']*avg['prediction_energy'])
                rows.append(dict(group=tag,model=label,field=kind,parents=n,seeds=len(items),
                    pooled_rms=np.sqrt(avg['total']),shared_rms=np.sqrt(avg['common']),
                    contrast_rms=np.sqrt(avg['difference']),fraction=avg['difference']/avg['total'],
                    zero=avg['zero'],interaction=avg['interaction'],amplitude=avg['predicted'],
                    alignment=(avg['product']/denom if denom>1.e-9 else ''),
                    sq_prediction=avg['prediction_energy'],sq_actual=avg['target_energy']))
                if kind=='action' and tag in ('post','idle','long','truechange'):
                    tests.append(dict(model=label,group=tag,**contrast(v['zero']-v['interaction'],4)))
    summarize(D/'results'/('split_'+stage),dict(components=rows,zero=tests))


if __name__=='__main__':
    run(sys.argv[1])
