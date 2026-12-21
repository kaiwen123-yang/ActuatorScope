"""Recompute the predeclared P28 secondary estimates and post-hoc warm-start comparison."""
import argparse,json
import numpy as np
from p28_score import receipt,put,paired,PANELS
from p26_score import RES,sha


def confirm(write=False):
    m,z=receipt("confirm")
    assert m["source"]==sha(RES/"p28_value.json") and not m["hardware"]
    assert m["roots"]==dict(extra1=28122104,extra2=28122105)
    names=m["methods"]
    assert names==["vote","point","expectation","negative","learned","joint","joint_point","exact41","joint41"]
    picks=z["picks"];rank=z["ranking"];actual=z["actual"]
    assert picks.shape==(4,3,9,2048) and picks.min()>=0 and picks.max()<7
    assert actual.shape==(2,2048,7) and np.isfinite(actual).all() and actual.min()>=0
    assert rank.shape==(4,3,2,2048,2) and np.isfinite(rank).all()
    rows=[];pairs=[];seedrows=[]
    for i,view in enumerate(m["panels"]):
        c=actual[i//2]-actual[i//2].min(1,keepdims=True)
        r=c[np.arange(2048),picks[i]]
        for j in range(3):
            threshold=m["thresholds"][i%2][j]
            assert threshold<=0.
            for a,ref,ix,batch in ((0,0,1,7),(1,5,6,8)):
                plan,score=rank[i,j,a].T
                old=picks[i,j,ref]
                assert np.all(plan!=old) and np.isin(plan,range(7)).all()
                np.testing.assert_array_equal(np.where(score<threshold,plan,old),picks[i,j,ix])
                top=np.argsort(score,kind="stable")[:41]
                check=old.copy();check[top]=plan[top]
                np.testing.assert_array_equal(check,picks[i,j,batch])
                if a==0:
                    np.testing.assert_array_equal(np.where(score<0.,plan,old),picks[i,j,3])
        u=r.mean(0)
        for k,n in enumerate(names):
            base=5 if k in (6,8) else 0
            on=picks[i,:,k]!=picks[i,:,base]
            delta=r[:,k]-r[:,base]
            per=u[k].reshape(256,8).mean(1)
            px=delta.mean(0).reshape(256,8).mean(1)
            rows.append(dict(panel=view,rule=n,reference=names[base],parents=256,changed=int(on.sum()),
                 rate=on.mean(),regret=u[k].mean(),delta=delta.mean(),worse=int((delta>1.e-6).sum()),
                 better=int((delta< -1.e-6).sum()),tail13=np.sort(per)[-13:].mean(),worst_parent=per.max(),
                 worst_increase=px.max(),worst_id=int(px.argmax()),worst_case=delta.max()))
            for s,seed in enumerate(m["seeds"]):
                seedrows.append(dict(panel=view,rule=n,seed=seed,regret=r[s,k].mean(),
                      changed=int(on[s].sum()),delta=delta[s].mean()))
        for j,k in [(j,0) for j in range(1,9)]+[(1,2),(1,3),(1,4),(6,5),(8,5),(6,1),(8,7)]:
            pairs.append(paired(view,names[j],names[k],"regret",u[j],u[k]))
    put("confirm_summary",rows,write);put("confirm_pairs",pairs,write);put("confirm_seeds",seedrows,write)


def extra(write=False):
    m,z=receipt("extension")
    assert not m["hardware"] and m["source"]==sha(RES/"p28_world.json") and m["panels"]==PANELS
    names=m["names"]
    assert names==["base","vote1280","residual1280","joint1280"]
    assert len(set(v["sha"] for v in m["models"] if v["trace"][-1][0]==1280))==9
    for s in m["seeds"]:
        assert len(set(r["order"] for r in m["models"] if r["seed"]==s))==1
    x=z["metrics"].astype(float);p=z["picks"]
    assert x.shape==(4,3,4,2048,5) and x.min()>=0 and np.isfinite(x).all()
    assert p.shape==x.shape[:-1] and p.max()<7 and p.min()>=0
    with np.load(RES/"p28_world.npz",allow_pickle=False) as old:
        np.testing.assert_array_equal(old["picks"][:,:,5],p[:,:,0])
        np.testing.assert_allclose(old["individual"][:,:,5],x[:,:,0][:,:,:,[0,4]],atol=3.e-5,rtol=3.e-6)
    with np.load(RES/"p28_value.npz",allow_pickle=False) as old:c=old["actual"]
    rows=[];pairs=[]
    for i,view in enumerate(PANELS):
        cost=c[i//2]-c[i//2].min(1,keepdims=True)
        np.testing.assert_allclose(cost[np.arange(2048),p[i]],x[i,...,4],atol=3.e-5,rtol=3.e-6)
        v=x[i].mean(0)
        for j,k in enumerate(names):
            rows.append(dict(panel=view,model=k,parents=256,dq=v[j,:,0].mean(),q=v[j,:,1].mean(),
                  iq=v[j,:,2].mean(),shaft=v[j,:,3].mean(),regret=v[j,:,4].mean(),
                  q95=np.quantile(v[j,:,1],.95)))
        for j,k in ((1,0),(2,0),(3,0),(2,1),(3,1)):
            for col,metric in enumerate(("dq","q","iq","shaft","regret")):
                pairs.append(paired(view,names[j],names[k],metric,v[j,:,col],v[k,:,col]))
    put("extension_summary",rows,write);put("extension_pairs",pairs,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    p.add_argument("--only",choices=["confirm","extension"])
    a=p.parse_args()
    if a.only!="extension":confirm(a.write)
    if a.only!="confirm":extra(a.write)
