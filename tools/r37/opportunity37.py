"""Finite-support diagnostic. Known worlds and realized payoffs are privileged upper bounds."""
import sys
import numpy as np
from scipy.special import ndtr
from base37 import D,load,write,get,sign,sha,SIGMA,UNIT
from draw37 import SET,basic_paths,duplicate
import plant37 as rk
import information37 as info
from table37 import csvfile

OUT=D/'information'/'support'


def common_bound():
    tag='acquire_future'
    vis,truth=basic_paths(tag)
    v=load(vis,'commands','rx')
    for a in v.values():
        np.testing.assert_array_equal(a[::2],a[1::2])
    z=load(truth,'param','end')
    u=v['commands']
    probe,_=info.program(tag,u)
    n,p,l=probe.shape
    tiler=lambda q:np.repeat(q,p,0)
    _,history,_=rk.propagate(tiler(z['param']),probe.reshape(n*p,l),tiler(z['end']),
                             tiler(u[:,-1]),u.shape[1])
    means=history[:,:,:3].reshape(n,p,l,3)
    rng=np.random.default_rng([SET[tag][0],3730])
    noise=duplicate(rng.normal(size=(n//2,l+info.H,3))*SIGMA)[:,:l]
    measured=rk.receive(means,noise[:,None])
    path=info.R/'real'/f'{tag}.npz'
    assert sha(path)==get(path.with_suffix('.json'))['sha']
    actual=load(path)
    np.testing.assert_array_equal(actual['packet'],measured)
    cost=actual['values']
    gain=cost[:,:,:1,0]-cost[...,0]
    within=(cost[...,1:]<=cost[:,:,:1,1:]+1e-7).all(-1)
    fine=actual['fine']
    valid=within&(fine<=fine[:,:,:1]+1e-7).all(-1)
    assert valid[...,0].all()
    oracle=np.where(valid,gain,-np.inf).max(-1)
    known=.5*(oracle[::2]+oracle[1::2])
    permitted=valid[::2]&valid[1::2]
    average=.5*(gain[::2]+gain[1::2])
    fixed=np.where(permitted,average,-np.inf).max(-1)
    difference=known-fixed
    assert difference.min()>-1.e-10
    observable=(measured[::2]!=measured[1::2]).any(-1)
    first=np.where(observable.any(-1),observable.argmax(-1)+1,l+1)
    standardized=((means[::2]-means[1::2])/SIGMA)**2
    raw=np.sqrt(standardized.sum(-1).cumsum(-1))
    outcome=[]
    for j in range(p):
        for k in range(l+1):
            blocked=first[:,j]>k
            classification=ndtr(.5*raw[:,j,k-1]) if k else np.full(n//2,.5)
            remaining=difference[:,j]*blocked
            outcome.append(dict(probe=j,packets=k,parents=n//2,identical=int(blocked.sum()),
                exact_unquantized_Bayes_accuracy=float(classification.mean()),
                clairvoyant_mrad=float(known[:,j].mean()),shared_mrad=float(fixed[:,j].mean()),
                gap_mrad=float(difference[:,j].mean()),unresolved_mrad=float(remaining.mean()),
                large_gap=int((difference[:,j]>.10).sum()),unresolved_large=int((remaining>.10).sum()),
                upper_mrad=float((known[:,j]-remaining).mean())))
    OUT.mkdir(exist_ok=True)
    csvfile(OUT/'availability.csv',outcome)
    write(OUT/'check.json',dict(rows=len(outcome),independent=n//2,
          branches=int(cost.shape[0]*cost.shape[1]*cost.shape[2]),
          score=sha(OUT/'availability.csv'),truth=sha(path),version=sign(__file__,info.__file__)))
    print('paired finite support',len(outcome),n//2)


if __name__=='__main__':
    common_bound()
