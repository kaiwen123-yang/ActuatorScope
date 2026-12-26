"""Reconcile the frozen training history with the signed graph and optimizer resume files."""
from pathlib import Path
import numpy as np
from core38 import D,DOC,read,write,sha,SEEDS
from latent_data38 import N
from latent_train38 import sources,EPOCHS,BATCH,LABELS
from latent_observer38 import METHODS
from queue38 import hashout,receipt
from training_report38 import emit


def train():
    rows,curves=[],[]
    graph=read(DOC/"latent_train.json")
    events=[]
    for name,job in graph.items():
        record=read(receipt(name))
        assert record["status"]=="ok" and record["job"]==job
        assert hashout(job)==record["out"]
        events.extend([(record["start"],1),(record["end"],-1)])
    times=sorted(events)
    for m in METHODS:
        for seed in SEEDS:
            f=N/"models"/f"{m}_{seed}.json"
            a=read(f)
            recipe=a["recipe"]
            assert sha(f.with_suffix(".pt"))==a["sha"] and sha(f.with_suffix(".resume"))==a["resume"]
            assert recipe["code"]==sources() and recipe["split"]==sha(N/"results/split.json")
            assert recipe["targets"]==sha(N/"results/targets.json") and recipe["epochs"]==EPOCHS==40
            assert len(a["curve"])==40 and recipe["batch"]==BATCH==512 and tuple(a["fields"])==LABELS
            rec=read(receipt("nmodel_"+m+"_"+str(seed)))
            rows.append(dict(model=m,seed=seed,parameters=a["parameters"],parents=65536,validation=1024,
                updates=recipe["steps"]*EPOCHS,job_seconds=rec["end"]-rec["start"],
                loop_seconds=a["curve"][-1]["seconds"],peak_allocated_mib=a["peak_mib"],
                weights=a["sha"],resume=a["resume"],record=sha(f)))
            last=0.
            for i,c in enumerate(a["curve"],1):
                assert c["seconds"]>last and c["epoch"]==i and c["train"][-1]>0
                assert np.isfinite(c["train"]+c["valid"]).all()
                last=c["seconds"]
                row=dict(model=m,seed=seed,epoch=i,cumulative_s=last)
                for part in ("train","valid"):
                    fields=(*LABELS,"gradient_norm") if part=="train" else LABELS
                    row.update(zip([part+"_"+k for k in fields],c[part],strict=True))
                curves.append(row)
    steps=sum(v["updates"]for v in rows)
    assert steps==184320 and len(rows)==len(set(r["weights"]for r in rows))==18 and len(curves)==720
    emit("latent_models",rows)
    emit("latent_curves",curves)
    info=dict(stage_seconds=times[-1][0]-times[0][0],
              max_jobs=int(max(np.cumsum([r[1]for r in times]))),steps=steps,weights=len(rows),
              sum_loop_seconds=sum(r["loop_seconds"]for r in rows),
              peak_allocated_mib=max(r["peak_allocated_mib"]for r in rows),
              graph=sha(DOC/"latent_train.json"),source=sha(__file__))
    write(DOC/"latent_training_check.json",info)
    print(info)


if __name__=="__main__":
    train()
