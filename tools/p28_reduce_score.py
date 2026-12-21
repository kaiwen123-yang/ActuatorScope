"""Recheck four scoring rules at identical fixed predictions plus offline matched switching."""
import argparse
import numpy as np
from p28_score import receipt,paired,RES,sha,put


def score(write=False):
    m,z=receipt("reduce")
    old,y=receipt("confirm")
    assert m["parent"]==sha(RES/"p28_confirm.json") and not m["hardware"] and m["peak"]<1.e-10
    v=z["picks"];j=z["jensen"].astype(float);gap=z["benefit"]
    assert v.shape==(4,3,4,2048) and v.max()<7
    assert gap.shape==j.shape==(4,3,2,2048)
    assert np.isfinite(gap).all() and gap.min()>=0. and np.isfinite(j).all() and j.min()>=-1.e-6
    np.testing.assert_array_equal(v[:,:,0],y["picks"][:,:,0])
    np.testing.assert_array_equal(v[:,:,3],y["picks"][:,:,2])
    rules=m["rules"]
    assert rules==["gated_mean","gated_cost","raw_mean","raw_cost","gated_cost41","raw_cost41"]
    rows=[];pairs=[]
    for i,panel in enumerate(old["panels"]):
        p=np.concatenate([v[i],v[i][:,[0,2]]],axis=1)
        for s in range(3):
            for t in range(2):
                ix=np.argsort(-gap[i,s,t],kind="stable")[:41]
                assert (p[s,t*2+1,ix]!=p[s,t*2,ix]).all()
                p[s,t+4,ix]=p[s,t*2+1,ix]
        cost=y["actual"][i//2]
        d=cost[np.arange(2048),p]-cost.min(1)
        u=d.mean(0)
        for k,name in enumerate(rules):
            ref=2 if k in (2,3,5) else 0
            h=u[k].reshape(256,8).mean(1)
            rows.append(dict(panel=panel,rule=name,reference=rules[ref],parents=256,
                regret=h.mean(),changed=int((p[:,k]!=p[:,ref]).sum()),delta=(u[k]-u[ref]).mean(),
                tail13=np.sort(h)[-13:].mean(),worst=h.max(),jensen_mrad=j[i,:,ref//2].mean()))
        for k,ref in ((1,0),(2,0),(3,0),(3,2),(3,1),(4,0),(5,2)):
            pairs.append(paired(panel,rules[k],rules[ref],"regret",u[k],u[ref]))
    put("reduce_summary",rows,write);put("reduce_pairs",pairs,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
