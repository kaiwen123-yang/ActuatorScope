"""Fixed 20-ms replication. Do not pool the primary and subsequent development roots."""
import argparse
import numpy as np
from p32_tables import RES,ROOT,SEEDS,LOADS,sha,receipt,put,paired
from p32_score import check_values,FIELDS

NAMES=["inc","six","weight_inc","weight_six","joint_inc","joint_six"]


def score(write=False):
    m,z=receipt("replica");old,ref=receipt("due20")
    assert m["plan"]==sha(ROOT/"experiments/phase1/p32_replica_plan.md")
    assert m["seeds"]==SEEDS and m["period"]==20 and m["names"]==NAMES
    assert m["loads"]=={"r_nominal":[32122103,1.],"r_heavy":[32122103,1.65],"r_shift":[32122104,1.65]}
    assert len(set(m["inputs"]))==24 and m["source"]==old["inputs"]
    np.testing.assert_array_equal(z["source"],ref["source"])
    y=z["metrics"].astype(float);a=z["choices"];b=z["anchors"]
    assert y.shape==(3,3,6,2048,6) and a.shape==b.shape==(3,3,6,2048,10) and b.max()<7
    changed=a!=b
    check_values(y,a,changed.sum(-1),np.zeros((2048,10),bool))
    assert changed.sum(-1).max()<=1 and not changed[:,:,::2].any() and not changed[...,8:].any()
    for j in (1,3,5):
        equal=changed[:,:,j].cumsum(-1)-changed[:,:,j]==0
        assert (a[:,:,j-1][equal]==b[:,:,j][equal]).all()
    summary=[];pairs=[];details=[]
    for i,key in enumerate(LOADS+["matched"]):
        ix=[i] if i<3 else [0,1]
        v=y[ix].mean(0);u=v.mean(0);tail=[]
        for j,name in enumerate(NAMES):
            parent=u[j].reshape(256,8,6).mean(1)
            tail.append(np.sort(parent[:,0])[-13:].mean())
            summary.append(dict(load=key,model=name,parents=256,**dict(zip(FIELDS,parent.mean(0))),
                tail13=tail[-1],worst=parent[:,0].max(),changed=int(changed[ix][:,:,j].sum()),
                episodes=len(ix)*3*2048))
        for j,k in ((1,0),(5,3),(4,2),(5,4),(3,2),(5,1),(3,1)):
            for col,metric in enumerate(FIELDS):
                p=paired(key,NAMES[j],NAMES[k],metric,u[j,:,col],u[k,:,col])
                pairs.append(p)
                if col==0:
                    diff=(u[j,:,0]-u[k,:,0]).reshape(256,8).mean(1)
                    d=(v[:,j,:,0]-v[:,k,:,0]).mean(1)
                    reg=key in ("matched","shift") and (j,k) in ((1,0),(5,3))
                    details.append(dict(load=key,model=NAMES[j],reference=NAMES[k],primary=int(reg),
                         delta=p["difference"],lo=p["lo"],hi=p["hi"],seed5101=d[0],seed5102=d[1],seed5103=d[2],
                         tail_delta=tail[j]-tail[k],help1=int((diff< -1).sum()),harm1=int((diff>1).sum()),
                         worst_parent=int(diff.argmax()),max_increase=diff.max(),
                         passed=int(p["hi"]<0 and d.max()<0 and tail[j]<=tail[k]) if reg else ""))
    assert sum(r["primary"] for r in details)==4
    for k,v in (("replica_summary",summary),("replica_pairs",pairs),("replica_detail",details)):put(k,v,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
