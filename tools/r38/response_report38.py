"""Read model signatures and average trajectory-level response scores."""
import csv
from collections import defaultdict
import numpy as np
from core38 import sha, read, write, signed, SEEDS
from records38 import STORE, export_csv
from response38 import FOLDS, WORK, MODES
import response38


def main():
    manifest = []
    for f in FOLDS:
        for mode in MODES:
            for seed in SEEDS:
                p = WORK/f"{f}_{mode}_{seed}"
                v = read(p.with_suffix(".json"))
                assert sha(p.with_suffix(".pt"))==v["weights"] and sha(p.with_suffix(".npz"))==v["output"]
                assert v["version"]["inputs"]==sha(STORE/"integrity.json")
                assert v["version"]["code"]==signed(response38.__file__,response38.model38.__file__)
                assert (v["version"]["fold"],v["version"]["mode"],v["version"]["seed"])==(f,mode,seed)
                manifest.append(dict(fold=f,method=mode,seed=seed,weights=v["weights"],prediction=v["output"],
                                     updates=v["version"]["updates"],parameters=v["params"],grad_gap=v["grad_check"]))
    export_csv("response_models.csv",manifest)
    rows = list(csv.DictReader((STORE/"response.csv").open()))
    keys = ("angle_mrad","current_A","peak_mae_A","last_mrad","angle_mae_mrad","current_mae_A")
    groups = defaultdict(lambda:defaultdict(list))
    for row in rows:
        key = row["fold"],row["method"],row["sensors"]
        groups[key][row["record"]].append(row)
    summary = []
    for (fold,m,s),records in groups.items():
        assert len(records)==(12 if fold=="H" else 3)
        for entry in records.values():
            assert len(entry)==(3 if m in MODES else 1)
            assert len(set(v["seed"]for v in entry))==len(entry)
        avg = {k:np.array([np.mean([float(v[k])for v in a])for a in records.values()]) for k in keys}
        summary.append(dict(fold=fold,model=m,sensors=s,records=len(records),
                            windows=sum(int(a[0]["windows"]) for a in records.values()),
                            **{k:float(q.mean())for k,q in avg.items()},worst_q=float(avg[keys[0]].max()),
                            worst_current=float(avg[keys[1]].max())))
    export_csv("response_summary.csv",summary)
    print(len(rows),len(summary),len(manifest),sum(x["updates"]for x in manifest))


if __name__=="__main__":
    main()
