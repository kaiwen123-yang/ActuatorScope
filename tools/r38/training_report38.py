"""Export aggregate learning curves after queue38.py verify training. Never exports weights."""
import csv
import math
from core38 import D, DOC, ROOT, TRAIN, SPEC, SEEDS, read, sha


def emit(name, rows):
    assert rows and all(list(row)==list(rows[0]) for row in rows)
    with (DOC/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    graph = read(DOC/"training.json")
    curves, outputs, pilots = [], [], []
    count = sum(SPEC[k][1] for k in TRAIN)
    seen = set()
    for item in graph.values():
        if item["args"][0]!="train38.py":
            continue
        if item["args"][1]=="pilot":
            method=item["args"][2]
            record=read(D/"results"/f"pilot_{method}.json")
            assert len(record["checks"])==6 and record["method"]==method
            for j,(length,loss,norm,delta,elapsed) in enumerate(record["checks"]):
                assert delta<.02 and norm>0 and math.isfinite(loss)
                pilots.append(dict(model=method,run=j+1,history=length,loss=loss,unclipped_norm=norm,
                                  relative_gradient_difference=delta,wall_s=elapsed))
            continue
        method,seed=item["args"][1],int(item["args"][2])
        model=D/"models"/f"{method}_{seed}.json"
        state=read(model)
        spec=state["recipe"]
        assert (method,seed) not in seen and seed in SEEDS
        seen.add((method,seed))
        assert spec["method"]==state["method"]==method and state["seed"]==spec["seed"]==seed
        assert all(sha(ROOT/f)==h for f,h in spec["code"].items())
        assert sha(D/"results/split.json")==spec["teacher"]
        assert sha(model.with_suffix(".pt"))==state["sha"]
        assert len(state["curve"])==spec["epochs"]==18
        assert state["steps"]*spec["batch"]==2*count*spec["epochs"]
        labels=state["fields"]
        assert len(labels)==len(set(labels))==12
        last=0.
        for e,data in enumerate(state["curve"],1):
            assert data["seconds"]>last and data["epoch"]==e
            last=data["seconds"]
            assert all(map(math.isfinite, data["train"]+data["valid"])) and data["train"][-1]>0
            row=dict(model=method,seed=seed,epoch=e,cumulative_s=last)
            for part in ("train","valid"):
                cols=labels+["gradient_norm"] if part=="train" else labels
                row.update(zip([part+"_"+k for k in cols],data[part],strict=True))
            curves.append(row)
        outputs.append(dict(model=method,seed=seed,train_parents=count,valid_parents=SPEC["valid"][1],
            epochs=e,batch=spec["batch"],steps=state["steps"],parameters=state["model_parameters"],
            peak_allocated_mib=state["peak_mib"],loop_s=last,initial_sha256=spec["base"],
            final_sha256=state["sha"],resume_sha256=sha(model.with_suffix(".resume")),
            record_sha256=sha(model)))
    assert (len(pilots),len(curves),len(outputs))==(42,378,21)
    assert len({r["final_sha256"] for r in outputs})==21
    for seed in SEEDS:
        for use_gru in (False,True):
            keys={r["initial_sha256"] for r in outputs if r["seed"]==seed and (r["model"]=="gru")==use_gru}
            assert len(keys)==1
    emit("training_pilot",pilots)
    emit("training_curves",curves)
    emit("training_models",outputs)
    print("Verified", len(outputs),"models",sum(r["steps"] for r in outputs),"steps",
          max(r["relative_gradient_difference"] for r in pilots),"pilot max relative gradient difference")


if __name__=="__main__":
    main()
