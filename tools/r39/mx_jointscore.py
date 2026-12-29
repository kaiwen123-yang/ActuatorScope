"""Twelve-cell joint check. No unobserved release value is used by the actor."""
import numpy as np
import json
from pathlib import Path
from mx_joint import *
from scipy.stats import t

def report(out):
    actions=np.load(dep("lock")/"policy.npz")
    truth=np.concatenate([np.load(dep(f"a{i}")/"outcomes.npz")["y"]for i in range(0,NTEST,SIZE_J)])
    assert truth.shape==(NTEST,2,4,4,2,2,len(FIELDS))
    table={};scores=[];check=[];deltas=[];probe=[]
    rows=np.arange(NTEST)[:,None];arms=np.arange(2)[None,:]
    for l,label in enumerate(BRANCHES):
        for b,B in enumerate(EST):
            for c,C in enumerate(CONTROL):
                p=actions["action"][:,None,b,c] if l else np.zeros((NTEST,1),int)
                cmd=actions["choices"][rows,arms,p,b,c]
                y=truth[rows,arms,p,b+1,cmd]
                assert y.shape==(NTEST,2,2,len(FIELDS))
                table[l,b,c]=y
                mean=y.mean((0,1,2))
                scores.append(dict(A=label,B=B,C=C,n=NTEST,build=int((p==0).sum()),press=int((p==1).sum()),
                    release=int((p==2).sum()),small=int((p==3).sum()),memory=int(cmd.sum()),
                    **dict(zip(FIELDS[:15],mean[:15]))))
                # Intervention effect of the second-stage controller under the same preparation.
                before=actions["prediction"][rows,arms,p,b,c]
                delta_hat=before[:,:,1]-before[:,:,0]
                actual=truth[rows,arms,p,b+1,:,:,FIELDS.index("full")].mean(-1)
                delta=actual[:,:,1]-actual[:,:,0]
                effect=delta[:,1]-delta[:,0]
                estim=delta_hat[:,1]-delta_hat[:,0]
                check.append(dict(A=label,B=B,C=C,n=NTEST,action_mae_N=np.mean(abs(delta-delta_hat)),
                    interaction_mae_N=np.mean(abs(estim-effect)),zero_gamma_N=np.mean(abs(effect)),
                    changed_vs_pool=int((cmd!=actions["choices"][rows,arms,p,b,0]).sum()),
                    opposite_sign=int((delta*delta_hat<0.).sum())))
    # Explicit same-controller mask. Only structured is trained with this same shared head.
    v=truth[:,:,:,:,1]
    for j,name in enumerate(NAMES):
        for b,B in enumerate(EST):
            avg=lambda a,m:v[:,:,a,m,:,2].mean((1,2))
            net=avg(0,b+1)-avg(j,b+1)
            motion=avg(0,0)-avg(j,0)
            read=avg(j,0)-avg(j,b+1)
            value=read-(avg(0,0)-avg(0,b+1))
            np.testing.assert_allclose(net,motion+value,rtol=0,atol=1.e-12)
            probe.append(dict(B=B,action=name,total_N=net.mean(),read_N=read.mean(),
                     extra_read_N=value.mean(),motion_N=motion.mean(),better=int((net>0.).sum())))
    for (a,b,c),v in table.items():
        for other in ((1-a,b,c),(a,b,1-c),(a,1,c),(a,0,c)):
            if other==(a,b,c) or (a,b,c)<other:continue
            ref=table[other]
            d=v-ref
            full=d[:,:,:,FIELDS.index("full")].mean((1,2))
            more=np.any(d[:,:,:,15:]>1.e-7,axis=3)
            primary=d[:,:,:,2]<-1.e-7
            ok=primary&~more&(d[:,:,:,5]<=1.e-7)&(d[:,:,:,11]<=1.e-7)
            deltas.append(dict(A=BRANCHES[a],B=EST[b],C=CONTROL[c],
                other_A=BRANCHES[other[0]],other_B=EST[other[1]],other_C=CONTROL[other[2]],n=NTEST,
                full_N=full.mean(),se=full.std(ddof=1)/np.sqrt(NTEST),lower=int((full< -1.e-7).sum()),
                peak_N=d[:,:,:,5].mean(),extra=more.mean(),strict=ok.mean()))
    for r in deltas:
        band=t.ppf(1-.025/len(deltas),r["n"]-1)*r["se"]
        r.update(low=r["full_N"]-band,high=r["full_N"]+band)
    export(out/"factorial.csv",scores)
    export(out/"counterfactual.csv",check)
    export(out/"paired.csv",deltas)
    export(out/"probe.csv",probe)
    result(dict(roots=NTEST,combinations=len(scores),pairs=len(deltas),branches=int(np.prod(truth.shape[:-1])),
                inputs=OFFSETS,seed=TEST))
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
