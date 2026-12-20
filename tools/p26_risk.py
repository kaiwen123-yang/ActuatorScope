"""Offline, post-hoc three-seed consensus. Predictions are fixed before using regret labels."""
import argparse,json
import numpy as np
from p26_score import table,RES,sha
from p21_score import compare


def inspect(panel,models,choices,observed):
    # Both original and three-way agreement decisions can be scored exactly
    # from stored action indices and the corresponding realized simulator costs.
    ids=models.index("grid")
    grid=choices[0,ids]
    rules=[]
    for name in ("guided","vote","bounded","longvote","longjoint","interaction"):
        if name not in models:continue
        i=models.index(name)
        actions=choices[:,i]
        agree=(actions==actions[0]).all(0)
        changed=actions!=grid
        use=agree & changed[0]
        sel=np.where(use,actions[0],grid)
        rules.append((name,i,use,sel,changed))
    base=observed[0,ids,:,4]
    anchor=base+observed[0,ids,:,13]
    rows=[]
    for name,i,use,sel,changed in rules:
        costs=observed[:,i,:,4]
        np.testing.assert_allclose(costs[~changed],np.broadcast_to(base,costs.shape)[~changed],atol=1e-6)
        np.testing.assert_allclose(costs[:,use],np.broadcast_to(costs[0,use],costs[:,use].shape),atol=1e-6)
        achieved=np.where(use,costs[0],base)
        # Compare against uniform thinning of single-seed switches to the same expected count.
        ratio=float(use.sum())/max(float(changed.sum()/3),1.)
        assert ratio<=1+1.e-7
        expected=base+ratio*(costs.mean(0)-base)
        gap=achieved-base
        c=compare(panel,name,"grid","regret_mrad",achieved.reshape(256,8),base.reshape(256,8))
        rows.append(dict(**c,total=len(grid),grid_regret=base.mean(),single_regret=costs.mean(),
                     single_changes=changed.sum()/3,changed=int(use.sum()),consensus_regret=achieved.mean(),
                     random_equal_count=expected.mean(),worse_segments=int((gap>1.e-6).sum()),
                     better_segments=int((gap< -1.e-6).sum()),loss_gt1=int((gap>1).reshape(256,8).any(1).sum()),
                     help_gt1=int((gap< -1).reshape(256,8).any(1).sum()),max_harm=gap.max(),
                     max_gain=-gap.min(),switch_from_anchor=int((sel!=0).sum()),
                     anchor_hurt=int((achieved-anchor>1).reshape(256,8).any(1).sum()),
                     grid_anchor_hurt=int((base-anchor>1).reshape(256,8).any(1).sum())))
    return rows


def main(write):
    rows=[]
    for name in ("stats","repeat"):
        f=RES/f"p26_{name}.npz"
        meta=json.loads(f.with_suffix(".json").read_text())
        assert meta["sha"]==sha(f)
        with np.load(f,allow_pickle=False) as z:
            p=z["picks"]
            x=z["metrics"].astype(float)
        if name=="stats":rows+=inspect("first",meta["labels"],p,x)
        else:
            for j,k in enumerate(meta["views"]):
                rows+=inspect(k,meta["labels"],p[:,j],x[:,j])
    table("risk",rows,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    main(cli.parse_args().write)
