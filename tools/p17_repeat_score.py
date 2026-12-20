"""Public audit of the locked P17 development repeat. No fitting or search."""
import argparse
import json
import math
import numpy as np
from p17_score import OUT, ROOT, contrast, weights, risk, put, load, hash_file, TEST


def intervals(x):
    return np.quantile(x,[.0125,.9875])


def bound(k,n):
    if k==n:
        return 1.
    a,b=0.,1.
    for _ in range(55):
        z=(a+b)/2
        if sum(math.comb(n,i)*z**i*(1-z)**(n-i) for i in range(k+1))>.025:
            a=z
        else:
            b=z
    return b


def tail(y):
    # Each resampled parent carries all eight episodes. Recompute the extreme set.
    n=len(y)//8
    k=math.ceil(len(y)*.01)
    order=np.argsort(-y)
    counts=np.rint(weights(n)*n).astype(int)
    remaining=np.full(len(counts),k)
    total=np.zeros(len(counts))
    for j in order:
        take=np.minimum(remaining,counts[:,j//8])
        total+=take*y[j]
        remaining-=take
        if remaining.max()==0:
            break
    assert remaining.max()==0
    return total/k


def score(write):
    dest=OUT/"p17_repeat.npz"
    info=json.loads(dest.with_suffix(".json").read_text())
    assert info["root"]==17122001 and info["threshold"]==.25 and info["parents"]==512
    assert info["sha"]==hash_file(dest) and info["code"]==hash_file(ROOT/"tools/p17_repeat.py")
    assert info["registered"]=="94a9c19de896d22ffca445c35d09ae8ff109e726"
    prev=set()
    for p in ("p15","p16",*TEST):
        prev.update(load(p)["inputs"])
    rows,groups=[],[]
    with np.load(dest,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["normal_inputs"],f["shift_inputs"])
        assert len(set(f["normal_inputs"]))==64 and not prev.intersection(f["normal_inputs"])
        for name in ("normal","shift"):
            y,a,w=[f[name+"_"+k] for k in ("cost","action","loss")]
            assert y.shape==(4096,3) and a.shape==(4096,2,12) and w.shape==(4096,2)
            assert a.max()<7 and np.isfinite(y).all() and np.isfinite(w).all() and w.min()>=0
            use=w[:,1]<=w[:,0]*.25
            np.testing.assert_array_equal(y[:,2],np.where(use,y[:,1],y[:,0]))
            same=(a[:,0]==a[:,1]).all(1)
            np.testing.assert_array_equal(y[same,0],y[same,1])
            task=np.arange(4096)//8%4
            rate=use.reshape(-1,4,8).mean((0,2))
            base=y[:,0]
            bt=tail(base)
            for index,key in ((1,"grid"),(2,"quarter")):
                v=y[:,index]
                stats=risk(v,base)
                d=(v-base).reshape(512,8).mean(1)
                lo,hi=intervals(np.einsum("ij,j->i",weights(512),d))
                tl,th=intervals(tail(v)-bt)
                upper=bound(stats["affected"],512)
                expected=((y[:,1]-base)*rate[task]) if index==2 else y[:,1]-base
                rows.append(dict(panel=name,method=key,episodes=4096,
                    used=int(use.sum()) if index==2 else 4096,gn4=base.mean(),rms=v.mean(),
                    random_expected=expected.mean(),**contrast(v-base),**stats,lo975=lo,hi975=hi,
                    risk_upper975=upper,tail_delta=stats["worst_rms"]-np.sort(base)[-41:].mean(),
                    tail_lo975=tl,tail_hi975=th,passes=int(upper<.10 and th<=0 and hi<0)))
                for t in range(4):
                    take=task==t
                    groups.append(dict(panel=name,method=key,task=t+1,**contrast((v-base)[take]),
                                       **risk(v[take],base[take])))
    put("repeat",rows,write)
    put("repeat_tasks",groups,write)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    score(parser.parse_args().write)
