"""Condition on the observed fixed masks. Only simulator parents are resampled."""
import argparse
import numpy as np
from p31_score import FIELDS,SEEDS,paired
from p31_fork_score import receipt,sha,ROOT,put

NAMES=["base","risk","blind","risk_wait","blind_wait"]
MODES=["ideal","arrival","post","busy"]


def score(write=False):
    m,z=receipt("clock")
    prior,original=receipt("confirm")
    assert m["seed"]==31122103 and m["seeds"]==SEEDS and m["models"]==NAMES and m["modes"]==MODES
    assert m["plan"]==sha(ROOT/"experiments/phase1/p31_clock_plan.md")
    assert m["fitted"]==prior["fitted"] and m["sources"]["confirm"]==prior["sha"]
    s,d=z["src"],z["missed"]
    assert s.shape==d.shape==(4,72,12) and s.min()>=-1 and (s<np.arange(12)*17).all()
    assert (s[0]==np.maximum(np.arange(12)*17-2,-1)).all() and (s[1:]==s[1]).all()
    assert (np.diff(s,axis=-1)>=0).all() and d[:2].max()==0
    for i,mode in enumerate(MODES[2:],2):
        src,t=receipt(mode)
        assert src["sha"]==m["sources"][mode]
        np.testing.assert_array_equal(t["timing"][:,:,2]>17,d[i])
        np.testing.assert_array_equal(t["fresh"],np.diff(s[i],axis=1,prepend=-1)>0)
    a,b,x=z["choices"],z["anchors"],z["metrics"].astype(float)
    assert x.shape==(4,3,5,2048,6) and a.shape==b.shape==(4,3,5,2048,12)
    assert a.max()<=7 and b.max()<=7 and a.min()>=0 and b.min()>=0
    for v in (a,b):assert ((v==7)==d[:,None,None,np.arange(2048)%72,:]).all()
    np.testing.assert_array_equal(a[0,:,:3],original["choices"][1,:,:3])
    np.testing.assert_array_equal(x[0,:,:3],original["metrics"][1,:,:3,:,:6])
    assert np.isfinite(x).all() and x.min()>=0 and x[...,4].max()<=1
    np.testing.assert_allclose(x[...,0],x[...,1]+2*x[...,2]+2*x[...,3]+10*x[...,4],rtol=3e-6,atol=1e-5)
    changed=a!=b
    assert not changed[:,:,0].any() and not changed[...,9:].any()
    q=changed[:,:,3:]
    for lag in (1,2):assert not (q[...,lag:] & q[...,:-lag]).any()
    # Prefix until and including the first change must be identical in each wait contrast.
    for j in (1,2):
        before=np.cumsum(changed[:,:,j],axis=-1)-changed[:,:,j]==0
        np.testing.assert_array_equal(a[:,:,j][before],a[:,:,j+2][before])
    rows=[];pairs=[];seeds=[]
    y=x.mean(1)
    for h,mode in enumerate(MODES):
        for i,arm in enumerate(NAMES):
            parent=y[h,i].reshape(256,8,6).mean(1)
            u=parent-y[h,0].reshape(256,8,6).mean(1)
            rows.append(dict(load=mode,model=arm,parents=256,**dict(zip(FIELDS,parent.mean(0))),
                 tail13=np.sort(parent[:,0])[-13:].mean(),worst=parent[:,0].max(),
                 held=int((a[h,0,i]==7).sum()),slots=2048*12,
                 changes=int(changed[h,:,i].sum()),issued_first9=int((a[h,:,i,:,:9]!=7).sum()),
                 hurt1=int((u[:,0]>1).sum()),help1=int((u[:,0]<-1).sum()),parent182=u[182,0],
                 worst_increase=u[:,0].max(),worst_parent=int(u[:,0].argmax())))
            for j,seed in enumerate(SEEDS):
                seeds.append(dict(load=mode,model=arm,seed=seed,**dict(zip(FIELDS,x[h,j,i].mean(0))),
                                  gap=(x[h,j,i,:,0]-x[h,j,0,:,0]).mean()))
        tests=[(i,h,0) for i in range(1,5)]+[(3,h,1),(4,h,2)]
        if h:tests.extend((i,0 if h==1 else 1,i) for i in range(5))
        for i,g,j in tests:
            ref=NAMES[j] if g==h else MODES[g]+"_"+NAMES[j]
            for k,name in enumerate(FIELDS):
                pairs.append(paired(mode,NAMES[i],ref,name,y[h,i,:,k],y[g,j,:,k]))
    for k,v in (("clock_summary",rows),("clock_pairs",pairs),("clock_seeds",seeds)):put(k,v,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
