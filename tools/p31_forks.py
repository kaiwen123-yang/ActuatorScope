"""Freeze action and exposure diagnostics; compare alternatives at the identical reached states."""
from pathlib import Path
import argparse,json
import numpy as np
from p19_bench import digest,store_json
from p26_train import configure
from p31_fit import load,scores,flatten,MODES,SEEDS,CODE
from p31_data import data,OLD

RULES=["base","one","value","risk","raw","blind","fixed","same_value","same_gap","same_one","same_blind"]


def evaluate(u):
    configure(5101)
    rec=json.loads((u/"private/policy.json").read_text())
    assert rec["code"]==CODE
    z=data(u,"diagnosis")
    x,a,y=flatten(z)
    ix=np.arange(len(a));out=[];stats=[]
    for s in SEEDS:
        r={k:next(v for v in rec["models"] if v["mode"]==k and v["seed"]==s) for k in MODES}
        v={k:scores(load(u,r[k]),x,a,k) for k in MODES}
        def apply(k,risk=True,cut=None):
            j,val=v[k][int(risk)]
            if cut is None:cut=r[k]["cal"]["cut"]
            return np.where(val<cut,j,a)
        risk=apply("three")
        count=int((risk!=a).sum())
        def same(j,score):
            q=a.copy()
            idx=np.argsort(score,kind="stable")[:count]
            q[idx]=j[idx]
            assert (q!=a).sum()==count
            return q
        alt=x[:,:,0].copy()
        alt[ix,a]=np.inf
        pred=alt.argmin(1)
        marks=[a,apply("one"),apply("three",False,0.),risk,apply("three",True,0.),apply("blind"),
               apply("three",True,-.5),same(*v["three"][0]),same(pred,alt[ix,pred]-x[ix,a,0]),
               same(*v["one"][1]),same(*v["blind"][1])]
        out.append(np.stack(marks))
        stats.append(np.stack([v["three"][0][1],v["three"][1][1],v["one"][1][1],v["blind"][1][1]]))
    f=u/"export/p31_forks.npz"
    assert not f.exists()
    np.savez_compressed(f,picks=np.stack(out).astype("u1"),targets=y[:,:,[0,2]],
       estimates=np.stack(stats),gap=np.sort(x[:,:,0],axis=1)[:,1]-x[ix,a,0])
    totals=[]
    for k in OLD:
        a0=data(u,k)
        v=a0["target"]
        totals.append(dict(group=k,states=int(v.shape[0]*v.shape[1]),
            agreement=float((v[:,:,:,0].argmin(2)==v[:,:,:,2].argmin(2)).mean()),
            target_lo=float(v[...,2].min()),target_hi=float(v[...,2].max())))
    store_json(f.with_suffix(".json"),dict(**rec,sha=digest(f),rules=RULES,scorer=digest(Path(__file__)),
                 counts=totals,hardware=False))
    print("PASS held-out reachability, paired alternatives and matched quotas")


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("u",type=Path)
    evaluate(cli.parse_args().u)
