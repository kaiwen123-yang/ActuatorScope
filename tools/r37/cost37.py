"""Closed-loop development scoring on every parent including unchanged and harmful cases."""
from pathlib import Path
import sys
import numpy as np

from base37 import D, load, save, sha, write, get, metrics, pair
import task37 as task
import control37 as sim


def reader(tag,name,seed,kind):
    file=sim.output(tag,name,seed,kind)
    rec=get(file.with_suffix('.json'))
    assert rec['sha']==sha(file) and rec['tag']==tag and rec['method']==kind
    assert rec['inputs']==get(task.ROOT/(tag+'.json'))
    return load(file)


def costs(a,y,pre):
    q=metrics(a[:,:,4:7],y)
    c=metrics(np.concatenate([pre,a[:,:,4:7]],1))
    dense=a[:,:,7:]
    sq=dense[...,4]-2*y*dense[...,5]+y*y
    d=np.column_stack([1000*np.sqrt(sq.mean(-1).clip(0.)),dense[...,0].max(-1),
            np.sqrt(dense[...,1].mean(-1)),dense[...,2].max(-1),np.sqrt(dense[...,3].mean(-1))])
    assert (d[:,1]+1e-10>=q[:,1]).all() and (d[:,3]+1e-10>=q[:,3]).all()
    return np.column_stack((q,c[:,1:],d))


def compare(alt,base,target,past):
    x=alt['trace']
    y=base['trace']
    report=alt['decision']
    assert np.array_equal(x[:,:,0],report[:,:,0])
    v=costs(x,target,past)
    w=costs(y,target,past)
    gain=w-v
    different=abs(x[:,:,0]-y[:,:,0])>1.e-7
    edits=abs(report[:,:,0]-report[:,:,1])>1.e-7
    future=report[:,:,3]>1.
    assert not (edits & future).any()
    # Different numerical implementations may differ by roundoff below a command quantum.
    first=np.where(different.any(1),different.argmax(1)+1,0)
    limits=(gain[:,1:9]<-1.e-7)
    dense=(gain[:,10:]<-1.e-7)
    both=limits.any(1)|dense.any(1)
    def any_pair(a):
        return a.reshape(-1,2).any(-1).astype(float)
    def proportions(mask):
        return pair(mask.mean(1))
    return dict(delta=pair(gain),measure=pair(v),reference=pair(w),
        issued=proportions(edits),postponed=proportions(future),
        planned=proportions(report[:,:,2]>0),
        actual_first=pair(different[:,0].astype(float)),actual_any=pair((first>0).astype(float)),
        first_hist=np.bincount(first,minlength=task.TOTAL+1),
        task_failed=any_pair(limits[:,:4].any(1)),overall_failed=any_pair(limits[:,4:].any(1)),
        dense_failed=any_pair(dense.any(1)),any_failed=any_pair(both),
        harm=any_pair(gain[:,0]<-1.e-7),alternatives=pair((gain[:,0]>.01).astype(float)),
        improved_clean=pair(((gain[:,0]>.01)&~both).astype(float)),
        peak_increase=any_pair((gain[:,[1,3,10,12]]< -1.e-7).any(1)),
        gain_if_first=pair(gain[:,0]*different[:,0]),
        guard_breach=proportions(report[:,:,8]>1.e-7),
        maximum_scenario_penalty=proportions(report[:,:,9]>1.e-7),
        first_worst_mrad=gain[:,0].reshape(-1,2).min(1),
        margins=pair(report[:,:,4:7].mean(1)),
        chosen_q=pair((report[:,:,5]*edits).mean(1)))


def score(tag,name,seed,kind):
    base=reader(tag,'anchor',0,'dev')
    alt=reader(tag,name,seed,kind)
    p,q=task.files(tag)
    target=load(p,'ref')['ref'][:,:task.TOTAL].astype('d')
    pre=load(q,'past')['past']
    result=compare(alt,base,target,pre)
    assert all(np.isfinite(k).all()for k in result.values())
    assert result['first_hist'].sum()==len(target)
    f=sim.ROOT/'scores'/f'{tag}_{name}_{seed}_{kind}.npz'
    save(f,**result)
    return sha(f)


if __name__=='__main__':
    name=sys.argv[1]
    seed=int(sys.argv[2])
    labels={}
    for tag in sys.argv[4:]:
        for kind in sys.argv[3].split(','):
            labels[tag+'_'+kind]=score(tag,name,seed,kind)
    write(sim.ROOT/'scores'/f'{name}_{seed}_{sys.argv[3].replace(",","_")}_{sys.argv[4]}.json',
          dict(sha=labels,source=sha(__file__)))
