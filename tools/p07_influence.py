"""AS-P07I. Post-score diagnostic on the registered nominal novel subset only."""
from pathlib import Path
import csv
from hashlib import sha256

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT, DATA = ROOT/"results", ROOT/"local/p07"


def read(name):
    with (OUT/("p07_"+name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    source = read("manifest")
    keep = np.array([r["source"] in ("unseen","unseen_gear") for r in source])
    meta = [r for r,yes in zip(source,keep) if yes]
    parents = [r["parent_id"] for r in meta[::8]]
    assert len(set(parents)) == 64 and np.array_equal(np.repeat(parents,8),[r["parent_id"] for r in meta])
    r = loadmat(DATA/"confirm_inputs.mat",variable_names=["ref"])["ref"][:,keep]
    y = loadmat(DATA/"confirm_labels.mat",variable_names=["q"])["q"][:,keep]
    for i,row in enumerate(meta):
        assert sha256(r[:,i].tobytes()).hexdigest() == row["reference_sha256"]
        assert sha256(y[:,i].tobytes(order="F")).hexdigest() == row["q_sha256"]
    ref = r.T.astype(float)
    cost = 1000*np.linalg.norm(y.transpose(1,2,3,0).astype(float)-ref[:,None,None],axis=-1)/np.sqrt(200)
    gap, best = cost-cost.min(-1,keepdims=True), cost.argmin(-1)
    scores = {(row["policy"],row["model"],row["controller"]):row for row in read("score")
              if row["view"]=="nominal" and row["group"]=="novel"}
    receipts = {(row["policy"],row["model"],int(row["seed"])):row for row in read("predictions")}
    result, original = [], None
    for policy, model in (("value","full"),("value","wide2"),("fixed","full"),("random","full")):
        picks = []
        for seed in ((0,) if model=="wide2" else (5101,5102,5103)):
            with np.load(DATA/"pred"/f"{policy}_{model}_{seed}.npz") as d:
                choice, q = d["choice"],d["qhat"]
            rec = receipts[policy,model,seed]
            assert sha256(q.astype("<f4").tobytes()).hexdigest() == rec["qhat_sha"]
            assert sha256(choice.astype("<i8").tobytes()).hexdigest() == rec["choice_sha"]
            inferred = np.linalg.norm(q[0,keep].astype(float)-ref[:,None,None],axis=-1)
            np.testing.assert_array_equal(choice[0,keep],inferred.argmin(-1))
            picks.append(choice[0,keep])
        picks = np.stack(picks)
        loss = gap[np.arange(512)[None,:,None],np.arange(2),picks]
        miss = loss > 1e-7
        drop = (best == 4) & (picks == 3)
        for k, ctrl in enumerate(("PI","PD","equal")):
            x = loss[...,k] if k < 2 else loss.mean(-1)
            row = scores[policy,model,ctrl]
            np.testing.assert_allclose([x.mean(),np.quantile(x,.95,axis=1,method="inverted_cdf").mean(),
                                        x.max()], [float(row[f]) for f in ("regret","regret_p95","regret_worst")],
                                       rtol=0,atol=1e-10)
        parent = loss.reshape(len(picks),64,8,2).mean((0,2))
        if original is None:
            original = parent
        change = (original-parent).mean(1)
        order = np.argsort(-np.abs(change),kind="stable")
        for i,name in enumerate(parents):
            sl = slice(8*i,8*i+8)
            errors = miss[:,sl].sum((0,1))
            rank = int(np.where(order == i)[0][0])
            result.append(dict(policy=policy,model=model,parent_id=name,
                strong=meta[8*i]["strong"],duration=meta[8*i]["duration"],common=meta[8*i]["common"],
                decisions_per_controller=8*len(picks),PI_misses=errors[0],PD_misses=errors[1],
                oracle085_of_16=int((best[sl]==4).sum()),down_to060=int(drop[:,sl].sum()),
                down_loss_sum_mrad=(loss[:,sl]*drop[:,sl]).sum(),loss_sum_mrad=loss[:,sl].sum(),
                PI_mrad=parent[i,0],PD_mrad=parent[i,1],equal_mrad=parent[i].mean(),
                value_full_minus_model_mrad=change[i],abs_rank=rank+1 if model!="full" or policy!="value" else "",
                excluding_this_parent_mrad=np.delete(change,i).mean(),
                excluding_largest_two_mrad=change[order[2:]].mean()))
        print(policy,model,loss.mean(),int(drop.sum()),(loss*drop).sum()/loss.sum())
        if parent is not original:
            print("top two", [parents[i] for i in order[:2]], "remaining", change[order[2:]].mean())
    with (OUT/"p07_influence.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=result[0],lineterminator="\n")
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main()
