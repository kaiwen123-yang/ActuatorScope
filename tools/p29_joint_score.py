"""Public C/D audit. Relative comparisons and errors are for paired complete parents."""
from pathlib import Path
import argparse
import numpy as np
from p29_prices_score import PANELS,KEYS,receipt,paired,summary,sha,RES,put

METRICS=["dq","q","iq","shaft"]


def score(write=False):
    m,z=receipt("joint");old,prev=receipt("prices")
    assert m["source"]==sha(RES/"p29_prices.json") and m["panels"]==PANELS and m["roots"]==KEYS
    names=m["names"]
    assert names==["control","vote_value","joint","raw_grad","no_risk","vote","fit_vote","weights_only","path_only"]
    assert m["training"]==19122001 and len(set(m["banks_sha"]))==64
    assert len(m["models"])==len({r["sha"] for r in m["models"]})==21
    fit=[]
    for s in m["seeds"]:
        u=[r for r in m["models"] if r["cfg"]["seed"]==s]
        assert {r["cfg"]["mode"] for r in u}==set(names[:7])
        assert len({r["cfg"]["order"] for r in u})==1 and len({r["cfg"]["inputs"] for r in u})==1
        for t in u:
            k=t["cfg"]["mode"]
            v=np.array(t["curve"])
            assert v.shape==(8,5) and np.isfinite(v).all() and v[-1,0]==1024
            fit.append(dict(model=k,seed=s,parameters=t["parameters"],updates=1024,train_end=v[-1,1],
                high_derivative=v[:,4].mean(),gradient_norm=v[:,2].mean(),gate=v[:,3].mean()))
    x=z["metrics"].astype(float);y=z["individual"].astype(float);p=z["picks"]
    a=z["coverage"].astype(float);d=z["diag"].astype(float);s=z["seeds"]
    assert x.shape==(8,9,2048,4) and y.shape==(8,3,9,2048)
    assert p.shape==(8,3,9,2,2048) and p.max()<7 and a.shape==(8,3,2048,3) and d.shape==(8,2,2048,4)
    for t in (x,y,a,d,s):assert np.isfinite(t).all() and t.min()>=0
    np.testing.assert_allclose(x[...,0],y.mean(1),rtol=2.e-6,atol=1.e-6)
    np.testing.assert_allclose(y.mean(-1),s[...,0],rtol=2.e-6,atol=1.e-6)
    assert (a[...,1]<=a[...,0]+1.e-5).all() and (a[...,0]<=a[...,2]+1.e-5).all()
    counts=[];seeds=[];pairs=[];banks=[];decisions=[];effects=[]
    for i,panel in enumerate(PANELS):
        actual=prev["actual"][i//2]
        cost=actual-actual.min(1,keepdims=True)
        result=cost[np.arange(2048),p[i]]
        regret=result.mean(0)
        for j,name in enumerate(names):
            row=x[i,j]
            counts.append(dict(panel=panel,model=name,parents=256,**dict(zip(METRICS,row.mean(0))),
                q95=np.quantile(row[:,1],.95),mean_regret=regret[j,0].mean(),expected_regret=regret[j,1].mean(),
                tail13=np.sort(regret[j,1].reshape(256,8).mean(1))[-13:].mean()))
            for k,seed in enumerate(m["seeds"]):
                seeds.append(dict(panel=panel,model=name,seed=seed,**dict(zip(METRICS,s[i,k])),
                    mean_regret=result[k,j,0].mean(),expected_regret=result[k,j,1].mean()))
            decisions.append(summary(panel,name,"expected_vs_own_mean",cost,p[i,:,j,1],p[i,:,j,0]))
            pairs.append(paired(panel,name+"_expected",name+"_mean","regret",regret[j,1],regret[j,0]))
        for j,name in enumerate(m["banks"]):
            banks.append(dict(panel=panel,bank=name,parents=256,
                **dict(zip(["best","separate","avg"],a[i,j].mean(0))),
                **dict(zip(["log_error","mechanical_fraction","drive_fraction","rank_distance"],
                  d[i,j-1].mean(0) if j else [""]*4))))
            if j<2:
                pairs.append(paired(panel,"impact",name,"best",a[i,2,:,0],a[i,j,:,0]))
        for j,k in [(0,k) for k in range(1,9)]+[(1,5),(2,5),(5,6),(7,1),(8,1)]:
            for col,metric in enumerate(METRICS):
                pairs.append(paired(panel,names[j],names[k],metric,x[i,j,:,col],x[i,k,:,col]))
            for col,key in enumerate(("mean_regret","expected_regret")):
                pairs.append(paired(panel,names[j],names[k],key,regret[j,col],regret[k,col]))
        for prev_id,oldname in enumerate(old["methods"]):
            prev_cost=cost[np.arange(2048),prev["choices"][i,:,prev_id,1]].mean(0)
            pairs.append(paired(panel,names[0],oldname,"dq",x[i,0,:,0],prev["metrics"][i,prev_id,:,0].astype(float)))
            pairs.append(paired(panel,names[0],oldname,"expected_regret",regret[0,1],prev_cost))
        for label,metric in (("dq",x[i,:,:,0]),("expected_regret",regret[:,1])):
            full,base,weight,path=metric[[0,1,7,8]]
            dd=full-weight-path+base
            for term,shift in (("weights_and_gate",weight-base),("path",path-base),
                               ("interaction",dd),("combined",full-base)):
                b=shift.reshape(256,8).mean(1)
                effects.append(dict(panel=panel,metric=label,term=term,delta=shift.mean(),
                                    improved=int((b<0.).sum()),worse1=int((b>1.).sum()),worst=b.max()))
    for name,rows in (("joint_summary",counts),("joint_seeds",seeds),("joint_pairs",pairs),
                      ("joint_decisions",decisions),("coverage",banks),("effects",effects),("fit",fit)):
        put(name,rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
