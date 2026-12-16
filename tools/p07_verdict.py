"""Reapply the AS-P07 comparative rules to public tables only. No model selection."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results"


def read(suffix):
    with (OUT/f"p07_score{suffix}.csv").open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[k] for k in ("policy","model","view","group","controller"))


def verdict():
    table = {key(r):r for r in read("")}
    runs = read("_runs")
    parents = {}
    for r in read("_parents"):
        parents.setdefault(key(r),{})[r["parent_id"]] = r
    comparisons = read("_comparisons")
    paired = {(key(r),r["ref_policy"],r["reference"],r["metric"]):r for r in comparisons}
    assert (len(table),len(runs),len(parents),len(paired)) == (432,1044,288,4284)
    weights = np.loadtxt(OUT/"p07_draws.csv",delimiter=",",skiprows=1)/64
    assert weights.shape == (2000,64) and np.all(weights.sum(1)==1)
    result = []
    for (left,p,m,metric),r in paired.items():
        if left[2:]!=("nominal","novel","equal") or metric!="regret":
            continue
        right = p,m
        def delta(view="nominal",controller="equal",name="regret"):
            i = view,"novel",controller
            return float(table[left[:2]+i][name])-float(table[right+i][name])
        a,b = parents[left],parents[right+left[2:]]
        ids = sorted(a)
        assert len(ids)==64 and set(ids)==set(b)
        d = np.array([float(a[i]["regret"])-float(b[i]["regret"]) for i in ids])
        lo,hi = np.quantile(weights@d,[.025,.975])
        np.testing.assert_allclose([lo,hi,d.mean()],[float(r[x]) for x in ("lo","hi","delta")],
                                   rtol=1e-7,atol=1e-9)
        leave = (d.sum()-d)/63
        friction = paired[left[:2]+("nominal","seen","equal"),p,m,"friction_mae"]
        pi,pd,stress,tail = delta(controller="PI"),delta(controller="PD"),delta("stress"),delta(name="regret_p95")
        def by_seed(method):
            return {int(z["seed"]):float(z["regret"]) for z in runs if key(z)==method+left[2:]}
        q,s = by_seed(left[:2]),by_seed(right)
        seeds = sorted((set(q)|set(s))-{0}) or [0]
        seed_delta = [q.get(i,q.get(0))-s.get(i,s.get(0)) for i in seeds]
        assert abs(np.mean(seed_delta)-d.mean()) < 1e-9
        record = dict(policy=left[0],model=left[1],ref_policy=p,reference=m,
                      parents=64,delta=d.mean(),lo=lo,hi=hi,pi=pi,pd=pd,stress=stress,
                      p95_delta=tail,parents_better=int(r["better"]),parents_worse=int(r["worse"]),
                      omit_one_low=leave.min(),omit_one_high=leave.max(),
                      seed_min=min(seed_delta),seed_max=max(seed_delta),
                      mu_delta=friction["delta"],mu_lo=friction["lo"],mu_hi=friction["hi"],
                      mean_supported=int(hi<0),control_pass=int(hi<0 and pi<0 and pd<0 and tail<=0 and stress<=0),
                      friction_pass=int(float(friction["hi"])<0))
        result.append(record)
    assert len(result)==34
    with (OUT/"p07_verdict.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for r in result:
        if r["policy"]=="value" and r["model"]=="full":
            print(r["ref_policy"],r["reference"],r["delta"],r["lo"],r["hi"],
                  "control",r["control_pass"],"mu",r["friction_pass"])


if __name__=="__main__":
    verdict()
