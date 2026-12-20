"""Audit post-hoc gate and posterior tests. Run p21_score.py first."""
import argparse
import json
import numpy as np
from p21_score import OUT,BASE,SEEDS,LEVELS,sha,table,compare,groups,check_code,validate

GATES=("no_gate","no_bias","unprojected","shift","average","rotated","gru_gate","gru_both")
VOTES=("guided","matched","plain","gru","no_bias","no_gate","unprojected","linear_vote")
COLS=((3,"dq_mrad"),(0,"q_mrad"),(1,"i_A"),(2,"shaft_Nm"),(7,"regret"))


def extras(tag,kinds,script,prior,actual):
    file=OUT/f"p21_{tag}.npz"
    info=json.loads(file.with_suffix(".json").read_text())
    check_code(script,info["cfg"]["additional" if tag=="gate" else "vote"])
    expected=[f"base_{kind}_{seed}" for kind in kinds for seed in SEEDS]
    assert file.is_file() and sha(file)==info["sha"]
    assert info["cfg"]["data"]==prior["cfg"]["data"]
    assert [r["name"] for r in info["models"]]==expected
    assert len(set(x["sha"] for x in info["models"]))==24
    orders={r["seed"]:r["order"] for r in prior["runs"]}
    assert all(r["order"]==orders[int(r["name"][-4:])] and r["steps"]==2048 for r in info["models"])
    with np.load(file,allow_pickle=False) as f:
        assert f["names"].tolist()==expected
        x=f["values"].astype(float)
        validate(x,f["pick"],actual)
    return {tag+"_"+kind:x[3*j:3*j+3] for j,kind in enumerate(kinds)}


def run(write,include_vote):
    file=OUT/"p21_stats.npz"
    prior=json.loads((OUT/"p21_receipt.json").read_text())
    assert prior["sha"]==sha(file)
    with np.load(file,allow_pickle=False) as f:
        names=f["names"].tolist()
        v=f["values"].astype(float)
        actual=f["actual"]
    group={"physical":v[:1]}
    for kind in BASE:
        group["base_"+kind]=v[[names.index(f"base_{kind}_{s}") for s in SEEDS]]
    group.update(extras("gate",GATES,"p21_gate.py",prior,actual))
    if include_vote:
        group.update(extras("vote",VOTES,"p21_worldvote.py",prior,actual))
    edges=[("base_guided","gate_"+x) for x in GATES]
    edges.extend([("gate_gru_gate","base_gru"),("gate_gru_both","base_gru")])
    if include_vote:
        edges.extend(("vote_guided",key) for key in group if key!="vote_guided")
        edges.extend(("vote_"+k,"base_"+k) for k in ("plain","matched","gru"))
        edges.extend(("vote_"+k,"physical") for k in VOTES[1:])
    averaged={k:v.mean(0) for k,v in group.items()}
    rows=[];pairs=[];runs=[]
    for key,y in group.items():
        if key=="physical":
            continue
        for i,seed in enumerate(SEEDS):
            runs.append(dict(model=key,seed=seed,**{metric:y[i,:,j].mean() for j,metric in COLS}))
    for panel,sel in groups():
        n=64 if panel.startswith("T") else 256
        for key,y in averaged.items():
            a=y[sel]
            rows.append(dict(panel=panel,model=key,parents=n,
                    **{metric:a[:,j].mean() for j,metric in COLS},
                    dq95=np.quantile(a[:,3],.95),q95=np.quantile(a[:,0],.95),
                    harm_gt1=int((a[:,7]>1).sum()),regret95=np.quantile(a[:,7],.95)))
        for a,b in edges:
            for j,metric in COLS:
                if j!=3 and panel!="all":
                    continue
                pairs.append(compare(panel,a,b,metric,averaged[a][sel,j].reshape(n,-1),
                                     averaged[b][sel,j].reshape(n,-1)))
    stem="extra" if include_vote else "gate"
    table(stem+"_summary",rows,write)
    table(stem+"_pairs",pairs,write)
    table(stem+"_seeds",runs,write)
    f=OUT/"p21_headroom.npz"
    meta=json.loads(f.with_suffix(".json").read_text())
    assert meta["sha"]==sha(f) and meta["main"]==prior["sha"]
    check_code("p21_headroom.py",meta["script"])
    with np.load(f,allow_pickle=False) as z:
        h=z["projected"].astype(float)
    assert h.shape==(8192,16) and np.isfinite(h).all()
    assert (h[:,12:]>=0).all() and (h[:,11]<=h[:,10]+1e-5).all()
    np.testing.assert_allclose(h[:,12:].sum(1),1,atol=1e-6)
    diag={"physical":h[:,0],"weights_only":h[:,1:10:3].mean(1),
          "residual_only":h[:,2:10:3].mean(1),"joint":h[:,3:10:3].mean(1),
          "oracle_vertex":h[:,10],"oracle_convex":h[:,11]}
    np.testing.assert_allclose(diag["physical"],averaged["physical"][:,3],atol=.001)
    np.testing.assert_allclose(diag["joint"],averaged["base_guided"][:,3],atol=.001)
    contrast=[]
    for panel,sel in groups():
        n=64 if panel.startswith("T") else 256
        for key,y in diag.items():
            contrast.append(dict(mean=y[sel].mean(),**compare(panel,key,"physical","dq_mrad",
                        y[sel].reshape(n,-1),diag["physical"][sel].reshape(n,-1))))
    table("headroom",contrast,write)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--include-vote",action="store_true")
    args=parser.parse_args()
    run(args.write,args.include_vote)
