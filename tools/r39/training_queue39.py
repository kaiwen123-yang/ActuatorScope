"""Six simultaneous model workers at most. No clock-based stop, no automatic publication."""
from base39 import *
import train39 as fit
from train39 import model,teach,loss
from jobs39 import job,run

MODELS=model.MODELS
ORDER=("joint","neural","direct","single","nodiff","separate","origin","never","reset","uncond")
assert set(ORDER)==set(model.METHODS)
ALL=[(m,s)for s in SEEDS for m in ORDER]
SOURCES=[SRC/x for x in ("objective39.py","joint39.py","servo39.py","teacher39.py","training_queue39.py")]
INPUTS=[teach.ROOT/"locked.json",OUT/"audit/joint_check.json",OUT/"audit/servo_check.json"]


def pilots():
    for m in ORDER:
        yield job(m,["train39.py","pilot",m],[MODELS/f"pilot_{m}.json"],pool="gpu",
                  sources=SOURCES,inputs=INPUTS)


def summary():
    records={}
    rows=[]
    for m,s in ALL:
        f,r,p=model.files(m,s)
        signature=read(p)
        assert signature["recipe"]==fit.recipe(m,s)and signature["source"]==fit.source()
        assert signature["steps"]==fit.EPOCHS*fit.STEPS and signature["model"]==sha(f)and signature["resume"]==sha(r)
        assert len(signature["curve"])==fit.EPOCHS
        state=fit.t.load(r,map_location="cpu",weights_only=True)
        weights=fit.t.load(f,map_location="cpu",weights_only=True)
        assert state["curve"]==signature["curve"]
        assert all(fit.t.equal(v,weights[k])for k,v in state["model"].items())
        assert {int(q["step"])for q in state["opt"]["state"].values()}=={signature["steps"]}
        records[f.stem]=sha(p)
        for i,entry in enumerate(signature["curve"]):
            assert entry["epoch"]==i+1 and np.isfinite(entry["valid"]).all()
            a=dict(method=m,seed=s,epoch=i+1,params=signature["parameters"],seconds=entry["elapsed"],
                peak_allocated_mib=signature["mib"][0],peak_reserved_mib=signature["mib"][1],
                train_loss=entry["train"][0],gradient_norm=entry["train"][-1])
            a.update(dict(zip(loss.FIELDS,entry["valid"],strict=True)))
            rows.append(a)
    export(MODELS/"epochs.csv",rows)
    write(MODELS/"locked.json",dict(weights=records,source=fit.source(),curves=sha(MODELS/"epochs.csv"),
          updates=len(ALL)*fit.EPOCHS*fit.STEPS))


def tasks():
    assert len(read(OUT/"state/pilots2.report.json")["tickets"])==len(ORDER)
    deps=[]
    for m,s in ALL:
        key=f"{m}_{s}"
        deps.append(key)
        yield job(key,["train39.py",m,s],model.files(m,s),pool="gpu",sources=SOURCES,
              inputs=[*INPUTS,MODELS/f"pilot_{m}.json",OUT/"state/pilots2.report.json"])
    yield job("lock",["training_queue39.py","lock"],[MODELS/"epochs.csv",MODELS/"locked.json"],
              deps=deps,sources=SOURCES+[SRC/"train39.py"])


if __name__=="__main__":
    if sys.argv[1]=="lock":
        summary()
    elif sys.argv[1]=="pilot":
        run("pilots2",pilots(),dict(cpu=1,gpu=5),check="--check"in sys.argv,reserve=16000)
    elif sys.argv[1]=="fit":
        run("learning",tasks(),dict(cpu=1,gpu=6),check="--check"in sys.argv,reserve=19600)
    else:
        raise ValueError(sys.argv[1])
