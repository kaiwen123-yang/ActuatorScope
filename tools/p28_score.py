"""Audit actions, paired effects, coverage and action-value work. All resampling units are parents."""
from pathlib import Path
import argparse,json,csv
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha
from p21_score import check_code
from p28_tables import put

PANELS=["first_dense","first_coarse","repeat_dense","repeat_coarse"]


def receipt(key):
    f=RES/f"p28_{key}.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert sha(f)==m["sha"]
    for k,h in m["code"].items():
        if (ROOT/"tools"/k).exists():assert sha(ROOT/"tools"/k)==h
        else:check_code(k,h)
    return m,np.load(f,allow_pickle=False)


def paired(view,name,ref,metric,x,y):
    return compare(view,name,ref,metric,x.reshape(256,8),y.reshape(256,8))


def evaluate(write=False):
    m,z=receipt("world");r,a=receipt("value")
    assert r["source"]==sha(RES/"p28_world.json") and m["panels"]==r["panels"]==PANELS
    assert m["training"]==19122001 and m["roots"]==dict(dev=27122101,cal=27122103,first=28122101,repeat=28122103)
    assert m["seeds"]==r["seeds"]==[5101,5102,5103] and not m["hardware"] and not r["hardware"]
    assert (r["train"],r["calibrate"])==(27122101,27122103) and r["quota"]==41
    assert len({t["sha"] for t in m["models"]})==15 and len({v["sha"] for v in r["models"]})==6
    for s in m["seeds"]:
        rec={k["cfg"]["task"]:k for k in m["models"] if k["cfg"]["seed"]==s}
        assert len(rec)==5 and all(t["trace"][-1][0]==1024 for t in rec.values())
        assert rec["stage"]["trace"][:12]==rec["pairvote"]["trace"][:12]
        assert len({t["cfg"]["order"] for t in rec.values()})==1
    assert all(t["trace"][-1][0]==768 for t in r["models"])
    names=m["methods"]
    assert names==["grid","longvote","oldvote","oldjoint","fitvote","pairvote","stage","joint",
                   "alternate","stage_nominal","paired_update","stage_wrong"]
    keys=r["methods"]
    assert keys==["stay","expected","risk","margin41","disagree41","expected41","risk41","shift41","no_probe41"]
    x=z["metrics"].astype(float);v=z["individual"].astype(float);p=z["picks"]
    y=z["seed_means"];cov=z["cover"].astype(float);d=z["diag"].astype(float)
    decisions=a["picks"];actual=a["actual"]
    assert actual.shape==(2,2048,7) and decisions.shape==(4,3,9,2048)
    assert x.shape==(4,12,2048,5) and v.shape==(4,3,12,2048,2)
    assert p.shape==v.shape[:-1] and p.max()<7 and decisions.max()<7
    assert cov.shape==d.shape==(4,3,2048,3) and (cov[...,1]<=cov[...,0]+1.e-5).all()
    for h in (x,v,y,cov,d,actual):assert np.isfinite(h).all() and h.min()>=0
    np.testing.assert_allclose(x[...,[0,4]],v.mean(1),rtol=2.e-6,atol=1.e-6)
    np.testing.assert_allclose(v.mean(3),y[...,[0,4]],rtol=2.e-6,atol=1.e-6)
    np.testing.assert_array_equal(p[:,:,5],decisions[:,:,0])
    assert ((decisions[:,:,3:]!=decisions[:,:,:1]).sum(3)==41).all()
    summary=[];pairs=[];coverage=[];ctrl=[];contrasts=[];seeds=[];sources=[]
    for i,view in enumerate(PANELS):
        cost=actual[i//2]-actual[i//2].min(1,keepdims=True)
        np.testing.assert_allclose(cost[np.arange(2048),p[i]],v[i,...,1],rtol=2.e-6,atol=1.e-6)
        for j,key in enumerate(names):
            score=x[i,j]
            excess=(score[:,0]-x[i,5,:,0]).reshape(256,8).mean(1)
            summary.append(dict(panel=view,model=key,parents=256,**dict(zip(m["fields"],score.mean(0))),
                q95=np.quantile(score[:,1],.95),dq95=np.quantile(score[:,0],.95),
                changed=(p[i,:,j]!=p[i,:,5]).mean(),worse1=int((excess>1.).sum()),worst=excess.max()))
            for u,s in enumerate(m["seeds"]):
                seeds.append(dict(panel=view,model=key,seed=s,**dict(zip(m["fields"],y[i,u,j]))))
        for j,k in ([(6,k) for k in range(12) if k!=6]+[(5,2),(5,4),(5,0),(7,5),(8,5),(9,5),(10,5),(3,2)]):
            for c,col in enumerate(m["fields"]):
                pairs.append(paired(view,names[j],names[k],col,x[i,j,:,c],x[i,k,:,c]))
        for j,bank in enumerate(("old","fit","pair")):
            coverage.append(dict(panel=view,bank=bank,parents=256,
                **dict(zip(("best_world","individual_contrast","mean_world"),cov[i,j].mean(0))),
                **dict(zip(("logfit","probe_spread","fraction_moved"),d[i,j].mean(0)))))
            if j<2:
                for c,col in enumerate(("best_world","individual_contrast","mean_world")):
                    pairs.append(paired(view,"pair",bank,col,cov[i,2,:,c],cov[i,j,:,c]))
        for key,left,right in [("fewer_vote_steps",9,5),("physical_at_frozen_vote",6,9),
                               ("total",6,5),("physical_at_full_vote",10,5)]:
            l=v[i,:,left,:,0];q=v[i,:,right,:,0]
            change=l-q
            sources.append(dict(panel=view,term=key,mean=change.mean(),
                seed1=change[0].mean(),seed2=change[1].mean(),seed3=change[2].mean(),
                parent_improved=int((change.mean(0).reshape(256,8).mean(1)<0.).sum())))
        picked=decisions[i]
        regrets=cost[np.arange(2048),picked]
        g=regrets.mean(0)
        for j,name in enumerate(keys):
            add=regrets[:,j]-regrets[:,0];byparent=add.mean(0).reshape(256,8).mean(1)
            on=picked[:,j]!=picked[:,0]
            h=g[j].reshape(256,8).mean(1)
            ctrl.append(dict(panel=view,rule=name,parents=256,regret=g[j].mean(),delta=add.mean(),
                changed=int(on.sum()),rate=on.mean(),harm=int((add>1.e-6).sum()),
                help=int((add< -1.e-6).sum()),harm_gt1=int((add>1.).sum()),
                parent_p95=np.quantile(h,.95),tail13=np.sort(h)[-13:].mean(),max_parent=h.max(),
                worst_increase=byparent.max(),worst_id=int(byparent.argmax()),worst_history=add.max()))
        for j,k in ([(j,0) for j in range(1,9)]+[(2,1),(6,5),(6,4),(6,7),(6,8),(4,3)]):
            contrasts.append(paired(view,keys[j],keys[k],"regret",g[j],g[k]))
    for key,table in [("world_summary",summary),("world_pairs",pairs),("cover",coverage),("world_seeds",seeds),
            ("decomposition",sources),("value_summary",ctrl),("value_pairs",contrasts)]:
        put(key,table,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    evaluate(p.parse_args().write)
