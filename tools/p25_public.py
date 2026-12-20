"""Reanalyse existing P11 file-level scores, not another independent hardware validation."""
from collections import defaultdict
import argparse,csv,io
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(folder,key):
    with (folder/f"p11_{key}.csv").open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def score(folder):
    sources=read(folder,"public_inputs")
    splits=read(folder,"public_splits")
    rows=read(folder,"public_scores")
    clusters={(r["dataset"],r["split"],r["record"]):r["cluster"]
              for r in read(folder,"real_transfer_files")}
    assert (len(sources),len(splits),len(rows))==(995,2180,7316)
    raw={(r["dataset"],r["record"]):r for r in sources}
    panels=defaultdict(lambda:defaultdict(list))
    for r in splits:
        panels[r["dataset"],r["split"]][r["role"]].append(r["record"])
    values=defaultdict(dict)
    for r in rows:
        if r["access"]!="history": continue
        dataset,key,record,method=r["dataset"],r["split"],r["record"],r["method"]
        assert record in panels[dataset,key]["evaluate"]
        score=values[dataset,key,record,method]
        seed=int(r["seed"])
        assert seed not in score
        score[seed]=float(r["rmse"])
    methods=("gru","transformer","mlp","hold","cv","diff","full","full_rls")
    assert len(panels)==24
    for (name,k),parts in sorted(panels.items()):
        train=parts["train"]
        test=parts["evaluate"]
        def hashes(group,key):
            return {raw[name,id][key] for id in group}
        assert not hashes(train,"sha256")&hashes(test,"sha256")
        repeated=hashes(train,"input_sha256")&hashes(test,"input_sha256")
        assert not hashes(train,"prefix_sha256")&hashes(test,"prefix_sha256")
        assert not hashes(train,"target_sha256")&hashes(test,"target_sha256")
        unique=np.array([raw[name,i]["input_sha256"] not in repeated for i in test])
        cluster=np.array([clusters.get((name,k,id),id) for id in test])
        units={r["unit"] for r in rows if r["dataset"]==name and r["split"]==k}
        assert len(units)==1
        def panel(m):
            out=[]
            for id in test:
                z=values[name,k,id,m]
                ids=[5101,5102,5103] if m in methods[:3] else [0]
                assert sorted(z)==ids
                out.append([z[i] for i in ids])
            return np.array(out)
        rmse={m:panel(m).mean(1) for m in methods}
        best=min(methods,key=lambda m:rmse[m].mean())
        diff=rmse["gru"]-rmse["transformer"]
        seed_gap=(panel("gru")-panel("transformer")).mean(0)
        leave=[diff[cluster!=c].mean() for c in np.unique(cluster) if (cluster!=c).any()]
        gaps=np.array([diff[cluster==c].mean() for c in np.unique(cluster)])
        yield dict(dataset=name,split=k,unit=units.pop(),train=len(train),test=len(test),
                   groups=len(gaps),repeated_input=sum(raw[name,i]["input_sha256"] in repeated for i in test),
                   **{m:v.mean() for m,v in rmse.items()},best_descriptive=best,
                   gru_minus_transformer=diff.mean(),group_equal_gap=gaps.mean(),
                   nonshared_gap=diff[unique].mean() if unique.any() else "",files_gru_better=int((diff<0).sum()),seed_gru_better=int((seed_gap<0).sum()),
                   min_seed_gap=seed_gap.min(),max_seed_gap=seed_gap.max(),
                   min_drop_group=min(leave) if leave else "",max_drop_group=max(leave) if leave else "",
                   reversal_drop_group=int(bool(leave) and min(leave)<0<max(leave)),
                   reversal_seed=int(seed_gap.min()<0<seed_gap.max()))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",type=Path,default=ROOT/"results")
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    rows=list(score(a.source))
    target=ROOT/"results/p25_public.csv"
    if a.write:
        s=io.StringIO()
        w=csv.DictWriter(s,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,".10g") if isinstance(v,float) else v for k,v in r.items()})
        target.write_bytes(s.getvalue().encode())
    with target.open(encoding="utf-8") as f:
        saved=list(csv.DictReader(f))
    assert len(rows)==len(saved)
    for r,t in zip(rows,saved):
        for k,v in r.items():
            if isinstance(v,float):
                assert np.isclose(v,float(t[k]),atol=1.e-8,rtol=1.e-8)
            else:
                assert str(v)==t[k]
    print("PASS",len(rows),"panels,",sum(r["test"] for r in rows),"test appearances")
    for key in ("reversal_seed","reversal_drop_group","repeated_input"):
        print(key,sum(r[key] for r in rows))
    print("GRU better",sum(r["gru_minus_transformer"]<0 for r in rows),
          "GRU first",sum(r["best_descriptive"]=="gru" for r in rows))
