"""Parent-matched decision scores, including a rate-controlled top-41 diagnostic."""
import argparse,json
import numpy as np
from p26_score import sha,ROOT,RES
from p21_score import compare,check_code
from p29_tables import put

KEYS={"main":29122101,"rep":29122102,"shift":29122103,"feedback":29122104}
PANELS=[k+"_"+v for k in KEYS for v in ("dense","coarse")]


def receipt(name):
    path=RES/f"p29_{name}.npz"
    m=json.loads(path.with_suffix(".json").read_text())
    assert sha(path)==m["sha"] and not m["hardware"] and m["seeds"]==[5101,5102,5103]
    for k,v in m["code"].items():
        if (ROOT/"tools"/k).exists():assert sha(ROOT/"tools"/k)==v,k
        else:check_code(k,v)
    return m,np.load(path,allow_pickle=False)


def paired(name,k,r,metric,a,b):
    return compare(name,k,r,metric,a.reshape(256,8),b.reshape(256,8))


def summary(panel,model,rule,c,picks,base):
    r=c[np.arange(2048),picks]
    old=c[np.arange(2048),base]
    change=r-old
    parent=r.mean(0).reshape(256,8).mean(1)
    gap=change.mean(0).reshape(256,8).mean(1)
    return dict(panel=panel,model=model,rule=rule,parents=256,regret=r.mean(),delta=change.mean(),
          changes=int((picks!=base).sum()),harm=int((change>1.e-6).sum()),help=int((change< -1.e-6).sum()),
          harm1=int((change>1.).sum()),tail13=np.sort(parent)[-13:].mean(),worst_parent=parent.max(),
          worst_rise=gap.max(),worst_index=int(gap.argmax()),worst_case=change.max())


def score(write=False):
    m,z=receipt("prices")
    assert m["panels"]==PANELS and m["roots"]==KEYS and len(set(m["inputs"]))==64
    assert m["prior"]==[sha(RES/k) for k in ("p27_results.json","p28_world.json")]
    assert m["methods"]==["grid","oldvote","pairvote"]
    c=z["actual"];p=z["choices"];aux=z["audit"].astype(float);x=z["metrics"].astype(float)
    assert p.shape==(8,3,3,2,2048) and p.max()<7 and c.shape==(4,2048,7)
    assert aux.shape==(8,3,3,2048,2) and x.shape==(8,3,2048,4)
    for t in (c,x,aux):assert np.isfinite(t).all() and t.min()>=-1.e-6
    assert (p[:,:,0]==p[:,:1,0]).all()
    rows=[];pairs=[];seed=[];sets=[]
    for i,panel in enumerate(PANELS):
        cost=c[i//2]-c[i//2].min(1,keepdims=True)
        for j,k in enumerate(m["methods"]):
            v=p[i,:,j,0];u=p[i,:,j,1]
            rank=aux[i,:,j,:,0]
            assert np.max(np.abs(rank[u==v]))<1.e-6
            limited=v.copy()
            for s in range(3):
                t=np.argsort(-rank[s],kind="stable")[:41]
                assert (u[s,t]!=v[s,t]).all()
                limited[s,t]=u[s,t]
            base=cost[np.arange(2048),v]
            for rule,action in (("mean",v),("expected",u),("quota41",limited)):
                r=cost[np.arange(2048),action]
                rows.append(dict(**summary(panel,k,rule,cost,action,v),dq=x[i,j,:,0].mean(),
                                 q=x[i,j,:,1].mean(),q95=np.quantile(x[i,j,:,1],.95),
                                 jensen=aux[i,:,j,:,1].mean()))
                if rule!="mean":
                    pairs.append(paired(panel,k+"_"+rule,k+"_mean","regret",r.mean(0),base.mean(0)))
                    for s,a in enumerate(m["seeds"]):
                        seed.append(dict(panel=panel,model=k,rule=rule,seed=a,changes=int((action[s]!=v[s]).sum()),
                                    regret=r[s].mean(),difference=(r[s]-base[s]).mean()))
            sets.append((panel,k,cost[np.arange(2048),u].mean(0),base.mean(0)))
        for prev in (0,1):
            j,k,a,b=sets[-3+prev]
            _,t,u,v=sets[-1]
            pairs.append(paired(panel,t+"_expected",k+"_expected","regret",u,a))
            p0=paired(panel,t+"_gain",k+"_gain","difference_in_change",u+b,v+a)
            p0["improvement_pct"]=""
            pairs.append(p0)
    for name,tab in (("prices_summary",rows),("prices_pairs",pairs),("prices_seeds",seed)):put(name,tab,write)


def continuation(write=False):
    m,z=receipt("continuation")
    assert m["source"]==sha(RES/"p29_prices.json") and m["seed"]==KEYS["feedback"]
    p=z["picks"];c=z["actual"]
    assert c.shape==(2,2048,7) and p.shape==(2,3,2,2,2048) and p.max()<7
    np.testing.assert_allclose(c[1],np.load(RES/"p29_prices.npz",allow_pickle=False)["actual"][3],
                               atol=1.e-9,rtol=1.e-9)
    opt=c.argmin(2)
    cost=c-c.min(2,keepdims=True);changed=opt[0]!=opt[1]
    rows=[];pairs=[]
    for j,v in enumerate(("dense","coarse")):
        for t,k in enumerate(("open","feedback")):
            y=cost[t];base=p[j,:,t,0]
            other=p[j,:,1-t,1]
            for rule,action in (("mean",base),("expected",p[j,:,t,1]),("opposite_law",other)):
                row=summary(v,k,rule,y,action,base)
                rows.append(dict(**row,true_changed=int(changed.sum()),
                      wrong_law_oracle=y[np.arange(2048),opt[1-t]].mean()))
                if rule!="mean":
                    ref=base if rule=="expected" else p[j,:,t,1]
                    pairs.append(paired(v+"_"+k,rule,"mean" if rule=="expected" else "expected",
                       "regret",y[np.arange(2048),action].mean(0),y[np.arange(2048),ref].mean(0)))
    put("continuation_summary",rows,write);put("continuation_pairs",pairs,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args();score(a.write);continuation(a.write)
