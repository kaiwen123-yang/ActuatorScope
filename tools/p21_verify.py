"""Cross-check published costs, frozen weights and the independent-parent friction diagnostic."""
import argparse
import csv
import json
import numpy as np
from p21_score import OUT,sha,table,compare,score,check_code,LEVELS,SEEDS,BASE
from p21_extra_score import run as extra_score


def audit_main():
    with np.load(OUT/"p21_stats.npz",allow_pickle=False) as f:
        truth=f["actual"].reshape(256,8,4,7)
    n=0
    with (OUT/"p20_parents.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["model"] in LEVELS:
                cost=truth[int(row["parent"]),:,LEVELS.index(row["model"])]
                np.testing.assert_allclose([cost[:,0].mean(),cost.min(1).mean()],
                    [float(row["anchor_mrad"]),float(row["oracle_mrad"])],atol=1e-10,rtol=0)
                n+=1
    assert n==1024
    print("PASS 2,048 MATLAB parent-layer reference values, including the seven-action minimum")


def audit_shift(write):
    records=[json.loads((OUT/name).read_text()) for name in (
             "p21_receipt.json","p21_gate.json","p21_vote.json","p21_hold.json")]
    weights=[records[0]["runs"],records[1]["models"],records[2]["models"],records[3]["weights"]]
    all_fits=sum(weights,[])
    assert len({r["sha"] for r in all_fits})==len(all_fits)==132
    assert sum(r["steps"] for r in all_fits)==245760
    jsonfile=OUT/"p21_shift.json"
    meta=json.loads(jsonfile.read_text())
    check_code("p21_shift.py",meta["code"])
    assert meta["parents"]==256 and meta["root"]==19122003 and not meta["hardware"]
    assert len(set(meta["inputs"]))==16 and sha(jsonfile.with_suffix(".npz"))==meta["sha"]
    groups=["base_"+k for k in BASE]+["gate_gru_gate"]+["vote_"+k for k in BASE]
    expected=[]
    for model in groups:
        head,kind=model.split("_",1)
        group=weights[("base","gate","vote").index(head)]
        for seed in SEEDS:
            expected.append(next(r["sha"] for r in group if r["name"]==f"base_{kind}_{seed}"))
    assert expected==meta["weights"]
    with np.load(jsonfile.with_suffix(".npz"),allow_pickle=False) as f:
        assert f["names"].tolist()==["grid"]+[f"{k}_{s}" for k in groups for s in SEEDS]
        data={k:f[k].astype(float) for k in ("stress_ref","stress")}
    rows=[];pairs=[];seeds=[];mean={}
    for panel,a in data.items():
        assert a.shape==(28,2048,7) and np.isfinite(a).all() and a.min()>=0.
        results={"grid":a[0]}
        for j,kind in enumerate(groups):
            results[kind]=a[1+j*3:4+j*3].mean(0)
            for i,seed in enumerate(SEEDS):
                z=a[1+j*3+i]
                seeds.append(dict(panel=panel,model=kind,seed=seed,dq_mrad=z[:,3].mean(),regret=z[:,6].mean()))
        mean[panel]=results
        for key,z in results.items():
            rows.append(dict(panel=panel,model=key,parents=256,episodes=2048,
                             dq_mrad=z[:,3].mean(),q_mrad=z[:,0].mean(),q95=np.quantile(z[:,0],.95),
                             i_A=z[:,1].mean(),tau_Nm=z[:,2].mean(),di_A=z[:,4].mean(),
                             dtau_Nm=z[:,5].mean(),regret=z[:,6].mean(),regret_gt1=(z[:,6]>1).sum()))
        for kind in ("base_guided","vote_guided"):
            for other in results:
                if kind==other:
                    continue
                for col,label in ((3,"dq_mrad"),(0,"q_mrad"),(1,"i_A"),(2,"tau_Nm"),(6,"regret")):
                    pairs.append(compare(panel,kind,other,label,results[kind][:,col].reshape(256,8),
                                         results[other][:,col].reshape(256,8)))
    for kind in groups:
        changed=mean["stress"][kind][:,3]-mean["stress"]["grid"][:,3]
        nominal=mean["stress_ref"][kind][:,3]-mean["stress_ref"]["grid"][:,3]
        row=compare("paired_change",kind,"grid","dq_mrad",changed.reshape(256,8),nominal.reshape(256,8))
        row["improvement_pct"]="NA"
        pairs.append(row)
    table("shift_summary",rows,write)
    table("shift_pairs",pairs,write)
    table("shift_seeds",seeds,write)
    print("PASS 132 distinct terminal models and 245760 optimizer steps, 27 models replayed out of parent sample")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write-shift",action="store_true")
    cli.add_argument("--main-only",action="store_true")
    opt=cli.parse_args()
    score(False,False)
    extra_score(False,False)
    audit_main()
    if not opt.main_only:
        extra_score(False,True)
        audit_shift(opt.write_shift)
