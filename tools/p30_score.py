"""Rebuild the P30 policy and hypothesis comparisons using public forecasts and choices."""
from pathlib import Path
import argparse,json
import numpy as np
from p26_score import ROOT,RES,sha
from p21_score import check_code,compare
from p30_tables import put

PANELS=[name+"_"+v for name in ("first","second","shift","feedback") for v in ("dense","coarse")]


def checked(name):
    path=RES/f"p30_{name}.npz"
    m=json.loads(path.with_suffix(".json").read_text())
    assert sha(path)==m["sha"] and not m["hardware"]
    for k,h in m.get("code",{}).items():
        if (ROOT/"tools"/k).exists():assert sha(ROOT/"tools"/k)==h,k
        else:check_code(k,h)
    return m,np.load(path,allow_pickle=False)


def pair(panel,k,r,metric,x,y):
    return compare(panel,k,r,metric,x.reshape(256,8),y.reshape(256,8))


def score(write=False):
    m,z=checked("policy");q,b=checked("banks")
    assert m["scoring"]==sha(ROOT/"tools/p30_eval.py") and m["test"]==q["panels"]==PANELS
    assert q["source"]==sha(RES/"p30_policy.json")
    assert m["train"]==["main_dense","main_coarse","fresh1_dense","fresh2_dense","fresh3_dense"]
    assert m["cal"]==["rep_dense","rep_coarse","fresh4_dense"]
    assert m["seeds"]==[5101,5102,5103] and len(set(m["inputs"]+m["test_inputs"]))==128
    assert len({v["sha"] for v in m["models"] if v["trace"][-1][0]==1024})==9
    names=m["methods"]+m["offline"]
    assert names==["vote","joint","blend","fixed","value","risk","no_sens","vote_only","shuffled",
                "same_value","same_margin","same_spread","value41","risk41","margin41","spread41",
                "shuffled41","no_sens41","vote_only41"]
    p=z["choices"];cost=z["actual"];candidates=z["candidates"];score=z["raw"];margin=z["margin"]
    assert p.shape==(8,3,19,2048) and p.max()<7 and cost.shape==(4,2048,7)
    assert candidates.shape==score.shape==(8,3,4,2048) and candidates.max()<7 and np.isfinite(score).all()
    assert margin.shape==(8,3,2048) and margin.min()>=0 and np.isfinite(cost).all() and cost.min()>=0.
    assert np.all((p[:,:,12:]!=p[:,:,:1]).sum(3)==41)
    assert np.all((p[:,:,9:12]!=p[:,:,:1]).sum(3)==(p[:,:,5:6]!=p[:,:,:1]).sum(3))
    picks=b["select"];x=b["metrics"].astype(float);s=b["individual"].astype(float)
    grid=b["grid"].astype(float);a=b["best"].astype(float);d=b["diag"].astype(float)
    assert picks.shape==(8,3,3,2,2,2048) and picks.max()<7 and x.shape==(8,3,2,2048,4)
    assert s.shape==(8,3,3,2,2048) and a.shape==(8,3,2048) and d.shape==(8,3,2048,5)
    assert grid.shape==(8,2048,4) and all(np.isfinite(v).all() for v in (x,s,a,d,grid))
    np.testing.assert_allclose(x[...,0],s.mean(2),atol=1.e-6,rtol=2.e-6)
    np.testing.assert_array_equal(p[:,:,:2],picks[:,0,:,:,0])
    assert np.max(d[:,1,:,4])>=0
    rows=[];pairs=[];small=[];banks=[];bp=[];cuts=[];seeds=[]
    for i,panel in enumerate(PANELS):
        base=p[i,:,0];actual=cost[i//2]-cost[i//2].min(1,keepdims=True)
        r=actual[np.arange(2048),p[i]]
        for l,seed in enumerate(m["seeds"]):
            for ix,mode in enumerate(("value","risk","no_sens","vote_only")):
                v=m["rules"][l][panel.split("_")[1]][mode]
                assert v["cut"]==min(v["grid"],key=lambda e:e["objective"])["cut"]
                cuts.append(dict(panel=panel,seed=seed,mode=mode,cal_fraction=v["q"],cutoff=v["cut"],
                    n_changed=int((p[i,l,ix+4]!=base[l]).sum())))
                # Scores were exported as float32. Ties close to the threshold cannot be resolved from them.
                certain=abs(score[i,l,ix]-v["cut"])>1.e-5
                pred=np.where(score[i,l,ix]<v["cut"],candidates[i,l,ix],base[l])
                np.testing.assert_array_equal(pred[certain],p[i,l,ix+4,certain])
        for j,k in enumerate(names):
            delta=r[:,j]-r[:,0]
            per=delta.mean(0).reshape(256,8).mean(1)
            parents=r[:,j].mean(0).reshape(256,8).mean(1)
            change=p[i,:,j]!=base
            rows.append(dict(panel=panel,rule=k,parents=256,regret=r[:,j].mean(),delta=delta.mean(),
                changed=int(change.sum()),help=int((delta< -1.e-6).sum()),harm=int((delta>1.e-6).sum()),
                harm1=int((delta>1.).sum()),tail13=np.sort(parents)[-13:].mean(),
                worst_parent=parents.max(),worst_increase=per.max(),worst_case=delta.max()))
            for l,seed in enumerate(m["seeds"]):
                seeds.append(dict(panel=panel,rule=k,seed=seed,regret=r[l,j].mean(),
                    changed=int(change[l].sum()),difference=delta[l].mean()))
            for group,mask in (("at_most_one",margin[i]<=1.),("above_one",margin[i]>1.)):
                if mask.any():
                    small.append(dict(panel=panel,rule=k,group=group,n=int(mask.sum()),
                        changed=int((mask&change).sum()),delta=delta[mask].mean(),
                        harm1=int((delta[mask]>1.).sum()),help1=int((delta[mask]< -1.).sum())))
        for j,k in [(j,0) for j in range(1,len(names))]+[(5,k) for k in (1,4,6,7,8,9,10,11)]+[(13,k) for k in (12,14,15,16,17,18)]:
            pairs.append(pair(panel,names[j],names[k],"regret",r[:,j].mean(0),r[:,k].mean(0)))
        for bank,label in enumerate(q["methods"]):
            for j,method in enumerate(q["branches"]):
                val=x[i,bank,j]
                regret=actual[np.arange(2048),picks[i,bank,:,j]]
                banks.append(dict(panel=panel,bank=label,method=method,parents=256,
                    **dict(zip(["dq","angle","iq","shaft"],val.mean(0))),
                    q95=np.quantile(val[:,1],.95),grid_dq=grid[i,:,0].mean(),
                    grid_improvement=100*(1.-val[:,0].mean()/grid[i,:,0].mean()),
                    best=a[i,bank].mean(),mean_regret=regret[:,1].mean(),expected_regret=regret[:,0].mean(),
                    **dict(zip(["fit","mechanical","drive","ranking","uncovered"],d[i,bank].mean(0)))))
                if j==1:
                    for col,metric in enumerate(("dq","angle","iq","shaft")):
                        bp.append(pair(panel,label+"_control",label+"_vote",metric,val[:,col],x[i,bank,0,:,col]))
                    bp.append(pair(panel,label+"_control","grid","dq",val[:,0],grid[i,:,0]))
                if bank:
                    for metric,va,vb in (("dq",val[:,0],x[i,0,j,:,0]),("best",a[i,bank],a[i,0]),
                                         ("expected_regret",regret[:,0].mean(0),r[:,j].mean(0))):
                        bp.append(pair(panel,label+"_"+method,"impact_"+method,metric,va,vb))
    for key,values in [("policy_summary",rows),("policy_pairs",pairs),("policy_seeds",seeds),("policy_margin",small),
                      ("cuts",cuts),("banks_summary",banks),("banks_pairs",bp)]:
        put(key,values,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
