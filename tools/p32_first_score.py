"""Describe first-disagreement interventions; post-hoc relative to the P32 replication."""
import argparse
import numpy as np
from p32_tables import sha,RES,receipt,put,paired,LOADS
from p32_score import FIELDS


def score(write=False):
    m,z=receipt("first")
    old,base=receipt("replica")
    assert m["source"]==sha(RES/"p32_replica.json") and m["swaps"]==[[0,1],[2,3],[4,5],[5,3],[3,5]]
    a=base["choices"];y=base["metrics"].astype(float)
    x=z["metrics"].astype(float)
    assert x.shape==(3,3,2,2048,6) and np.isfinite(x).all() and x.min()>=0 and x[...,4].max()<=1
    np.testing.assert_allclose(x[...,0],x[...,1]+2*x[...,2]+2*x[...,3]+10*x[...,4],rtol=3e-6,atol=1e-5)
    rows=[];pairs=[]
    for j,(receiver,donor) in enumerate(m["swaps"]):
        before=y[:,:,receiver]
        after=y[:,:,donor] if j<3 else x[:,:,j-3]
        changed=(a[:,:,receiver]!=a[:,:,donor])
        first=changed.argmax(-1);on=changed.any(-1)
        assert int(on.sum())==m["counts"][j]
        np.testing.assert_array_equal(before[~on],after[~on])
        if j<3:
            ref=base["anchors"][:,:,donor]
            single=ref!=a[:,:,donor]
            np.testing.assert_array_equal(single.any(-1),on)
            np.testing.assert_array_equal(single.argmax(-1),first)
        for i,group in enumerate(LOADS+["matched"]):
            ix=[i] if i<3 else [0,1]
            u=after[ix].mean((0,1));b=before[ix].mean((0,1))
            model=old["names"][receiver]+"_take_"+old["names"][donor]
            for col,label in enumerate(FIELDS):
                pairs.append(paired(group,model,old["names"][receiver],label,u[:,col],b[:,col]))
            delta=(u-b).reshape(256,8,6).mean(1);v=delta[:,0];indices=first[ix][on[ix]]
            rows.append(dict(load=group,receiver=old["names"][receiver],donor=old["names"][donor],
               parents=256,episodes=on[ix].size,diverged=len(indices),median_tick=np.median(indices),
               delta=v.mean(),median_delta=np.median(v),trim5_each=np.sort(v)[5:-5].mean(),
               best_parent=int(v.argmin()),best=v.min(),worst_parent=int(v.argmax()),worst=v.max(),
               without_best=np.sort(v)[1:].mean(),without_worst=np.sort(v)[:-1].mean(),
               improved=int((v< -1e-9).sum()),harmed=int((v>1e-9).sum()),
               p110=v[110],track110=delta[110,1],iq110=delta[110,2],shaft110=delta[110,3],
               saturation110=delta[110,4]))
    put("first_detail",rows,write);put("first_pairs",pairs,write)
    print("PASS executed substitutions",m["counts"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
