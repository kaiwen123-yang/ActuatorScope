"""Run the shared-input ablations and lock every final epoch, including negative controls."""
from base39 import *
from jobs39 import job,run
import branch_train39 as train
import branch39 as model
from branch_train39 import ROOT,METHODS,STEPS,EPOCHS,FIELDS,LOCK,t

STATIC=[SRC/q for q in ("branch39.py","branch_train39.py","branch_queue39.py","step_layer39.py",
       "alias_model39.py","alias_train39.py","alias_features39.py","contrast39.py")]
PILOTS=ROOT/"pilot/locked.json"


def inputs():
    return [train.data.F/"state/fitted.json",model.flow.ROOT/"report/step_check.json",
            ROOT/"report/contrast_result.json",OUT/"state/lawdata.report.json"]


def preliminary():
    for m in METHODS:
        yield job(m,["branch_train39.py","pilot",m],[train.pilotfile(m)],pool="gpu",inputs=inputs(),sources=STATIC)
    yield job("check",["branch_queue39.py","compare"],[PILOTS,ROOT/"report/branch_pilots.csv"],deps=METHODS,sources=STATIC)


def compare():
    items=[]
    stamps={}
    for name in METHODS:
        f=train.pilotfile(name)
        a=read(f)
        assert a["method"]==name and a["source"]==train.source()
        assert a["updates"]==8 and a["pairs"]>0 and a["restart_gap"]<1.e-5
        stamps[name]=sha(f)
        items.append(dict(method=name,initial=a["initial"],parameters=a["parameters"],active=a["counted"],
             updates=a["updates"],shared=a["pairs"],perturb=a["perturbation"],mib=a["peak_mib"],seconds=a["seconds"],
             gradient=a["checks"][0],statistics=a["checks"][1],repeat=a["checks"][2],step_resume=a["restart_gap"]))
    assert len(set(a["initial"]for a in items))==1
    export(ROOT/"report/branch_pilots.csv",items)
    write(PILOTS,dict(receipts=stamps,source=train.source(),table=sha(ROOT/"report/branch_pilots.csv")))
    print(len(items),max(r["mib"]for r in items),flush=True)


def training():
    records=[]
    for s in SEEDS:
        for m in METHODS:
            name=f"{m}_{s}"
            files=model.files(m,s)
            yield job(name,["branch_train39.py",m,s],files,pool="gpu",sources=STATIC,
                 inputs=[*inputs(),PILOTS,train.pilotfile(m),train.old.f.manifest(s)])
            records.append(name)
    yield job("lock",["branch_queue39.py","freeze"],[LOCK,ROOT/"report/branch_epochs.csv"],
           deps=records,sources=STATIC)


def seal():
    allrows=[]
    checked={}
    for s in SEEDS:
        for m in METHODS:
            f,ck,r=model.files(m,s)
            state=read(r)
            assert state["weight"]==sha(f)and state["resume"]==sha(ck)
            assert state["spec"]==train.spec(m,s) and state["source"]==train.source()
            assert state["updates"]==STEPS*EPOCHS and len(state["curve"])==EPOCHS
            saved=t.load(ck,map_location="cpu",weights_only=True)
            result=t.load(f,map_location="cpu",weights_only=True)
            assert all(t.equal(v,saved["model"][k])for k,v in result.items())
            assert saved["curve"]==state["curve"]
            assert {int(v["step"])for v in saved["opt"]["state"].values()}=={STEPS*EPOCHS}
            for j,item in enumerate(state["curve"]):
                assert item["epoch"]==j+1
                allrows.append(dict(method=m,seed=s,epoch=j+1,train=item["train"][0],
                  seconds=item["elapsed"],memory_mib=state["peak_mib"],
                  **dict(zip(FIELDS,item["valid"],strict=True))))
            checked[f.stem]=sha(r)
    assert len(checked)==36 and len(allrows)==864
    export(ROOT/"report/branch_epochs.csv",allrows)
    write(LOCK,dict(rows=len(allrows),updates=len(checked)*STEPS*EPOCHS,weights=checked,
          source=train.source(),curve=sha(ROOT/"report/branch_epochs.csv")))
    print(len(checked),len(allrows),flush=True)


if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="compare":
        compare()
    elif stage=="freeze":
        seal()
    elif stage=="pilots":
        run("branchpilot",preliminary(),dict(cpu=1,gpu=4),reserve=19900,check="--check"in sys.argv)
    elif stage=="train":
        assert read(PILOTS)["source"]==train.source()
        run("branchfit",training(),dict(cpu=1,gpu=6),reserve=26000,check="--check"in sys.argv)
    else:
        raise ValueError(stage)
