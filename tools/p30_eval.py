"""Apply the frozen split policy, controls, and matched-rate diagnostics to whole new cohorts."""
from pathlib import Path
import argparse,json
import numpy as np
from p26_train import configure
from p26_model import SEEDS
from p19_bench import digest,store_json
from p30_features import TRAIN,CAL,TEST,ROOTS,data
from p30_head import load,choose,source,CODE,NAMES,LEARNED

DIAG=["value41","risk41","margin41","spread41","shuffled41","no_sens41","vote_only41"]
SIG={**CODE,Path(__file__).name:digest(Path(__file__))}


def apply(x,nets,rules):
    picks,cand=choose(x,nets,rules)
    original=picks[0]
    assert np.array_equal(original,x[:,:,0].argmin(1))
    assert np.array_equal(picks[1],x[:,:,22].argmin(1))
    marked=[]
    for name in DIAG:
        k=name[:-2]
        if k in cand:other,order=cand[k]
        else:
            scores=(x[:,:,1] if k=="margin" else x[:,:,1]/(x[:,:,5]+.1)).copy()
            scores[np.arange(len(x)),original]=np.inf
            other=scores.argmin(1);order=scores.min(1)
        j=np.argsort(order,kind="stable")[:41]
        z=original.copy();z[j]=other[j]
        assert np.sum(z!=original)==41
        marked.append(z)
    # Diagnostic batch rules never enter the single-history application path.
    single,_=choose(x[:26],nets,rules,False)
    np.testing.assert_array_equal(single,picks[:len(single),:26])
    return np.concatenate([picks,np.stack(marked)]),np.stack([cand[k][0] for k in LEARNED]),np.stack([cand[k][1] for k in LEARNED])


def evaluate(t):
    meta=json.loads((t/"private/decision.json").read_text())
    assert meta["inputs"]==source(t,TRAIN+CAL) and meta["code"]==CODE
    assert meta["train"]==TRAIN and meta["cal"]==CAL
    nets=[load(t,meta,s) for s in SEEDS]
    rows=[]
    for key in TEST:
        v=data(t,key)
        feat=v["feat"]
        choices=[];candidates=[];raw=[]
        for i,net in enumerate(nets):
            cuts=meta["rules"][i][key.split("_")[1]]
            p,c,sv=apply(feat[i],net,cuts)
            choices.append(p);candidates.append(c);raw.append(sv)
        choices=np.stack(choices)
        for j in (0,1):
            np.testing.assert_array_equal(choices[:,j],v["select"][0,:,:,j,0])
        assert np.array_equal(feat[:,:,:,0].argmin(-1),choices[:,0])
        margin=np.sort(feat[:,:,:,0],axis=2)[:,:,1]-feat[:,:,:,0].min(2)
        rows.append(dict(choices=choices.astype("u1"),candidates=np.stack(candidates).astype("u1"),
            raw=np.stack(raw).astype("f"),margin=margin.astype("f"),actual=v["actual"],
            select=v["select"].transpose(0,1,3,4,2),grid=v["grid"],metrics=v["metrics"].mean(1,dtype=float).astype("f"),
            individual=v["metrics"][... ,0],best=v["best"],diag=v["diag"]))
        print("PASS",key,flush=True)
    p=t/"export/p30_policy.npz";b=t/"export/p30_banks.npz"
    assert not p.exists() and not b.exists()
    for j in range(0,8,2):np.testing.assert_array_equal(rows[j]["actual"],rows[j+1]["actual"])
    def pack(keys):return {k:np.stack([r[k] for r in rows]) for k in keys}
    np.savez_compressed(p,**pack(("choices","candidates","raw","margin")),actual=np.stack([r["actual"] for r in rows[::2]]))
    np.savez_compressed(b,**pack(("select","grid","metrics","individual","best","diag")))
    store_json(p.with_suffix(".json"),dict(**meta,sha=digest(p),test=TEST,roots=ROOTS,offline=DIAG,
         scoring=digest(Path(__file__)),test_inputs=source(t,TEST),hardware=False))
    store_json(b.with_suffix(".json"),dict(sha=digest(b),source=digest(p.with_suffix(".json")),panels=TEST,
         methods=["impact","cover","fit"],branches=["vote_value","control"],hardware=False))
    print("PASS frozen policies, individual and quota checks")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("t",type=Path)
    configure(5101);evaluate(p.parse_args().t)
