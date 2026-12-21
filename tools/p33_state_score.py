"""Causal decomposition on an already-seen P32 shift and short-window common-prefix audits."""
from pathlib import Path
import argparse
import numpy as np
from p33_tables import RES,ROOT,sha,receipt,put,paired,compare
from p33_model_score import FIELDS

NAMES=[f"mix{i}" for i in range(8)]+["freeze0","freeze7","correct0","correct7","shared7"]
BASIS=["weight","joint","corrected_joint"]


def trace(write=False):
    m,d=receipt("trace")
    assert m["source"]==sha(RES/"p32_replica.json") and m["names"]==NAMES and m["seed"]==32122104
    y=d["metrics"].astype(float);x=d["trace"].astype(float);ids=d["choices"];tv=d["tv"]
    assert y.shape==(3,13,2048,6) and ids.shape==(3,13,2048,10) and x.shape==(3,13,256,10,5)
    assert np.isfinite(y).all() and np.isfinite(x).all() and y.min()>=0. and x.min()>=0.
    assert (tv>=0).all() and (tv<=1.000001).all() and not x[:,8:10,:,:,3].any()
    np.testing.assert_allclose(y[...,0],y[...,1]+2*y[...,2]+2*y[...,3]+10*y[...,4],atol=1e-5,rtol=3.e-6)
    with np.load(RES/"p32_replica.npz",allow_pickle=False) as old:
        for k,j in ((0,3),(7,5)):
            np.testing.assert_array_equal(ids[:,k],old["choices"][2,:,j])
            np.testing.assert_array_equal(y[:,k],old["metrics"][2,:,j])
    np.testing.assert_array_equal(y[:,12],y[:,0])
    for i,k in ((0,10),(7,11),(0,8),(7,9)):np.testing.assert_array_equal(ids[:,i,:,0],ids[:,k,:,0])
    assert (ids[:,7,:,0]==ids[:,12,:,0]).all()
    rows=[];effect=[];times=[];pairs=[]
    a=y.mean(0);t=x.mean(0);units=a.reshape(13,256,8,6).mean(2)
    for i,k in enumerate(NAMES):
        if i!=12:
            base=7 if i in (9,11) else 0
            delta=units[i,:,0]-units[base,:,0]
            rows.append(dict(model=k,parents=256,**dict(zip(FIELDS,a[i].mean(0))),
                  tail13=np.sort(units[i,:,0])[-13:].mean(),worst=units[i,:,0].max(),p110=units[i,110,0],
                  reference=NAMES[base],harm1=int((delta>1).sum()),worst_increase=delta.max(),
                  changed_episode=(ids[:,i]!=ids[:,base]).any(-1).mean()))
        for j in range(10):
            for label,ix in (("all",slice(None)),("p110",slice(110,111))):
                times.append(dict(group=label,model=k,tick=j,ms=20*j,**dict(zip(m["fields"],t[i,ix,j].mean(0))),
                    tv_to_weight=tv[:,(0 if i==7 else 1),ix,j].mean() if i in (7,12) else ""))
    for i,j in [(k,0) for k in range(1,9)]+[(9,7),(10,0),(11,7),(7,6),(7,5),(7,3)]:
        for col,f in enumerate(FIELDS):
            pairs.append(paired("shift",NAMES[i],NAMES[j],f,a[i,:,col],a[j,:,col]))
    for bit,name in enumerate(("history","future","prior")):
        on=[i for i in range(8) if i&(1<<bit)];off=[i^(1<<bit) for i in on]
        for col,f in enumerate(FIELDS):
            u=a[on,:,col].mean(0);v=a[off,:,col].mean(0)
            r=paired("factor",name,"off",f,u,v)
            effect.append(dict(**r,p110=(u-v).reshape(256,8).mean(1)[110]))
    for i,j in ((7,0),(12,0),(11,7),(10,0),(9,7),(8,0)):
        for k,f in enumerate(m["fields"][:3]):
            effect.append(dict(**compare("state",NAMES[i],NAMES[j],f,t[i,:,:,k],t[j,:,:,k]),
                               p110=(t[i,110,:,k]-t[j,110,:,k]).mean()))
    for key,items in (("states",rows),("intervention",pairs),("factor",effect),("propagation",times)):put(key,items,write)


def rank(write=False):
    m,d=receipt("rank")
    assert m["source"]==sha(RES/"p32_replica.json") and m["plan"]==sha(ROOT/"experiments/phase1/p33_budget_plan.md")
    _,orig=receipt("trace")
    x=d["metrics"].astype(float)
    assert x.shape==(3,2048,10,3,13) and np.isfinite(x).all() and x[:,:,:,:,:6].min()>-1.1e-6
    assert np.isin(x[...,6:10],np.arange(7)).all()
    np.testing.assert_array_equal(x[:,:,:,0,8],orig["choices"][:,0])
    np.testing.assert_array_equal(x[:,:,:,1,8],orig["choices"][:,12])
    for k in (1,2):np.testing.assert_array_equal(x[:,:,:,k,9],x[:,:,:,0,9])
    for k in range(3):
        np.testing.assert_array_equal(x[...,3+k][x[...,6+k]==x[...,9]],0.)
    rows=[];pairs=[];conf=[]
    parent=x.reshape(3,256,8,10,3,13)
    names=m["fields"]
    for group,g in (("all",slice(None)),("p110",slice(110,111))):
        for j in list(range(10))+[-1]:
            ax=parent[:,g,:,slice(j,j+1) if j>=0 else slice(None)]
            for i,k in enumerate(BASIS):
                arr=ax[...,i,:].reshape(-1,13)
                rows.append(dict(group=group,model=k,tick=j,points=len(arr),**dict(zip(names[:6],arr[:,:6].mean(0))),
                          base_match=(arr[:,6]==arr[:,9]).mean(),rule_match=(arr[:,8]==arr[:,9]).mean(),
                          margin=arr[:,10].mean(),bias=arr[:,12].mean()))
    for i,j in ((1,0),(2,0),(2,1)):
        for k,name in enumerate(names[:6]):
            a,b=[parent[...,which,k].mean((0,2)) for which in (i,j)]
            pairs.append(compare("same_prefix",BASIS[i],BASIS[j],name,a,b))
        u=x[...,i,:];v=x[...,j,:]
        better=u[...,0]<v[...,0]-1.e-6
        changed=u[...,8]!=v[...,8]
        worse=u[...,5]>v[...,5]+1.e-6
        for key,mask in (("all",np.ones_like(changed)),("changed",changed),
                        ("better_action",better),("small_margin",v[...,10]<=1.),("large_margin",v[...,10]>1.)):
            conf.append(dict(model=BASIS[i],reference=BASIS[j],group=key,points=int(mask.sum()),
                  different=int((mask&changed).sum()),better_action=int((mask&better).sum()),
                  worse_regret=int((mask&worse).sum()),better_action_worse_decision=int((mask&worse&better).sum()),
                  gap_regret=(u[...,5]-v[...,5])[mask].mean()))
    for k,v in (("rank",rows),("rank_pairs",pairs),("disagreement",conf)):put(k,v,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args();trace(a.write);rank(a.write)
