"""Supplement: equal peak, squared command sum, and variation. Only training prefixes."""
from itertools import combinations
from scipy.io import savemat
import jax
import numpy as np
from orth_active import read,fit,information,BASE
import causal_kernel as ck


def main():
    h,p=read("train")
    prefix=h[:,:,0,:68].copy().reshape(-1,68,6)
    bank=[]
    for plus in combinations(range(10),5):
        a=-np.ones(10)
        a[list(plus)]=1
        if a[0]>0 and np.count_nonzero(np.diff(a))==3:
            bank.append(np.r_[a,0.])
    bank=(np.asarray(bank)*.024).astype("f")
    plan=np.concatenate([np.tile(p[0,:68],(len(bank),1)),np.repeat(bank,17,axis=1)[:,:172]],axis=1)
    estimate=jax.jit(jax.vmap(fit))
    score=jax.jit(jax.vmap(jax.vmap(information,in_axes=(None,0)),in_axes=(0,None)))
    vals=np.concatenate([np.asarray(score(estimate(a),plan)) for a in np.split(prefix,8)])
    assert np.isfinite(vals).all()
    keep=[]
    for _ in range(4):
        candidates=[n for n in range(len(bank)) if n not in keep]
        keep.append(max(candidates,key=lambda n: vals[:,keep+[n]].max(1).mean()))
    print("training only",keep,np.bincount(vals[:,keep].argmax(1),minlength=4))
    design=bank[keep].T
    savemat(BASE/"equal_design.mat",{"suffix":design})
    ck.write_rows("equal_design.csv",[dict(index=i+1,slot=keep.index(i)+1 if i in keep else 0,
                 sign_pattern=''.join('p' if v>0 else 'm' for v in b[:10]),mean_train_info=vals[:,i].mean())
                 for i,b in enumerate(bank)])


if __name__=="__main__":
    main()
