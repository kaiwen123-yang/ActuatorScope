"""Paired, parent-level confirmation on the P27 supplemental development root."""
import argparse,json
import numpy as np
from p27_cross_score import put
from p21_score import compare
from p26_score import ROOT,RES,sha

METHODS=["grid","longvote","vote","joint","locked","locked_no_action","locked_no_event",
         "wrong_action","wrong_event","all_replay","transfer","constant_gate"]
FIELDS=["dq","q","iq","shaft","regret","gate","gate_spread","anchor_gain"]


def score(write=False):
    f=RES/"p27_follow.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert m["seed"]==27122103 and not m["hardware"] and m["sha"]==sha(f)
    assert m["primary"]==sha(RES/"p27_results.json")
    assert m["fields"]==FIELDS and m["methods"]==METHODS and m["seeds"]==[5101,5102,5103]
    assert set(m["code"])=={"p27_follow_eval.py","p27_follow.py"}
    assert all(v==sha(ROOT/"tools"/k) for k,v in m["code"].items())
    assert len(set(m["sources"]))==16 and len(m["models"])==6
    assert {(r["mode"],r["seed"]) for r in m["models"] if r["trace"][-1][0]==1024}=={
        (k,s) for k in METHODS[5:7] for s in m["seeds"]}
    with np.load(f,allow_pickle=False) as z:
        a=z["metrics"].astype(float);p=z["picks"]
    assert a.shape==(2,3,12,2048,8) and np.isfinite(a).all() and a[...,:7].min()>=0
    assert p.shape==a.shape[:-1] and p.min()>=0 and p.max()<7 and a[...,5].max()<=1
    assert a[:,:,5,:,6].max()<1.e-6
    anchor=a[...,4]+a[...,7]
    assert np.allclose(anchor,anchor[0,0,0],atol=2.e-5,rtol=2.e-6)
    assert (p[:,:,0]==p[:,0:1,0]).all() and (a[:,:,0]==a[:,0:1,0]).all()
    assert (a[...,4][p==0]==np.broadcast_to(a[...,4]+a[...,7],p.shape)[p==0]).all()
    summary=[];pairs=[];seeds=[];tails=[]
    contrasts=[("locked",b) for b in METHODS if b!="locked"]+[
        ("joint","vote"),("joint","grid"),("vote","longvote"),("transfer","vote"),
        ("wrong_action","locked"),("wrong_event","locked")]
    for i,view in enumerate(("dense","coarse")):
        v=a[i].mean(axis=0)
        for j,k in enumerate(METHODS):
            for s,seed in enumerate(m["seeds"]):
                seeds.append(dict(panel=view,model=k,seed=seed,**dict(zip(FIELDS,a[i,s,j].mean(0)))))
        for g in range(5):
            panel=view+(f"_T{g}" if g else "")
            mask=np.ones(2048,bool) if not g else np.arange(2048)//8%4==g-1
            n=mask.sum()//8
            x=v[:,mask]
            for j,k in enumerate(METHODS):
                summary.append(dict(panel=panel,model=k,parents=n,**dict(zip(FIELDS,x[j].mean(0))),
                    dq95=np.quantile(x[j,:,0],.95),q95=np.quantile(x[j,:,1],.95),
                    regret95=np.quantile(x[j,:,4],.95)))
            for k,b in contrasts:
                j,l=METHODS.index(k),METHODS.index(b)
                for c in (range(5) if not g else [0]):
                    left=x[j,:,c].reshape(n,8);right=x[l,:,c].reshape(n,8)
                    row=compare(panel,k,b,FIELDS[c],left,right)
                    pairs.append(row)
                    if c in (0,1,4):
                        delta=(left-right).mean(1)
                        tails.append(dict(panel=panel,model=k,reference=b,metric=FIELDS[c],parents=n,
                            worse1=int((delta>1).sum()),better1=int((delta< -1).sum()),
                            p95=np.quantile(delta,.95),worst=delta.max(),
                            worst_parent=int(np.flatnonzero(mask)[delta.argmax()*8]//8),
                            pick_change=np.mean(p[i,:,j][:,mask]!=p[i,:,l][:,mask])))
    for key,items in (("follow_summary",summary),("follow_pairs",pairs),
                      ("follow_tail",tails),("follow_seeds",seeds)):
        put(key,items,write)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    score(parser.parse_args().write)
