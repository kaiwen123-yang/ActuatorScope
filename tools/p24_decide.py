"""Offline decision diagnostic using one calibration score per parent, not per frame."""
import argparse
import json
from pathlib import Path
import numpy as np
from p21_score import sha,check_code,compare
from p24_score import VIEWS,table,OUT

POLICIES = ("anchor","grid","unanimous","flat","scaled","width")


def factors(x,kind):
    g,w = x[:,0],x[:,1:]
    if kind=="flat":
        return g,np.ones_like(g)
    if kind=="scaled":
        return g,np.maximum(1.,abs(w-g[:,None]).max(1))
    if kind=="width":
        return g,np.maximum(1.,np.ptp(w,axis=1))
    raise ValueError(kind)


def threshold(x,y,kind):
    g,s = factors(x,kind)
    # Worst optimistic error over *all* non-anchor plans and eight related histories.
    worst = ((g-y)/s).reshape(-1,8*6).max(1)
    rank = int(np.ceil((len(worst)+1)*.9))
    return max(0.,np.sort(worst)[rank-1])


def decision(x,policy,k=0.):
    g,w = x[:,0],x[:,1:]
    if policy=="anchor":
        lower = np.zeros_like(g)
    elif policy=="grid":
        lower = g
    elif policy=="unanimous":
        lower = w.min(1)
    else:
        g,s = factors(x,policy)
        lower = g-k*s
    # Baseline wins every zero tie.
    chosen = np.column_stack([np.zeros(len(g)),lower]).argmax(1)
    return chosen,lower


def assess(z,view,idx):
    cal,test = z["cal"][idx],z["new"][idx]
    assert cal.shape==test.shape==(2048,5,6)
    realized = {}
    for p in POLICIES:
        k = threshold(cal,z["cal_truth"],p) if p in POLICIES[3:] else 0.
        j,lb = decision(test,p,k)
        realized[p] = (k,j,lb)
    true = z["new_truth"]
    assert true.shape==(2048,6)
    gain = np.column_stack([np.zeros(len(true)),true])
    rows = []
    for level in range(5):
        keep = np.ones(2048,bool) if not level else np.arange(2048)//8%4==level-1
        n = int(keep.sum()//8)
        panel = view if not level else view+"_T"+str(level)
        best = gain.max(1)[keep]
        base = gain[np.arange(len(true)),realized["grid"][1]][keep]
        for p,(k,j,lb) in realized.items():
            sel = j[keep]!=0
            utility = gain[np.arange(len(true)),j][keep]
            harm = utility < -1e-8
            violation = ((lb[keep]-true[keep])>1e-8).reshape(n,-1).any(1)
            c = compare(panel,p,"grid","extra_cost",(-utility).reshape(n,8),(-base).reshape(n,8))
            # At the same number of switches, the expected value of uniform random
            # thinning of grid switches needs no Monte Carlo or access to any test label
            # in the decision function. Counts are used only for this scoring diagnostic.
            base_sel = realized["grid"][1][keep]!=0
            assert sel.sum() <= base_sel.sum() or p=="unanimous"
            frac = sel.sum()/max(int(base_sel.sum()),1)
            rows.append(dict(**c,threshold=k,segments=n*8,switch=int(sel.sum()),
                       same_rate_grid_mrad=base.mean()*frac if frac<=1 else "",
                       same_rate_grid_harm=(base< -1e-8).sum()*frac if frac<=1 else "",
                       loss_vs_anchor=int(harm.sum()),hurt_parents=int(harm.reshape(n,8).any(1).sum()),
                       hurt_gt1_parents=int((utility< -1.).reshape(n,8).any(1).sum()),
                       benefit_mrad=utility.mean(),regret_mrad=(best-utility).mean(),
                       switch_benefit_mrad=utility[sel].mean() if sel.any() else "",
                       worst_loss_mrad=max(0.,-utility.min()),
                       any_bound_violation=int(violation.sum()) if p in POLICIES[3:] else ""))
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--write",action="store_true")
    a = cli.parse_args()
    file = a.out/"p24_margins.npz"
    meta = json.loads(file.with_suffix(".json").read_text())
    stat = json.loads((a.out/"p24_stats.json").read_text())
    assert meta["sha"]==sha(file) and meta["inputs"]==stat["sources"]
    assert meta["seed"]==24122001 and meta["cal"]==22122001 and not meta["hardware"]
    check_code("p24_margins.py",meta["code"])
    with np.load(file,allow_pickle=False) as z, np.load(a.out/"p24_stats.npz",allow_pickle=False) as prior:
        rows = []
        for i,v in enumerate(VIEWS):
            part = assess(z,v,i)
            assert abs(part[1]["regret_mrad"]-prior[v][0,:,2].astype(float).mean())<1e-6
            rows.extend(part)
    table(a.out,"decisions",rows,a.write)


if __name__=="__main__":
    main()
