"""Each feature and training subgraph can complete after its own upstream seed."""
from base39 import *
from jobs39 import job,run
import alias_train39 as fit
from alias_train39 import f,p,F,PILOT,TRAIN,VALID,TEST
from alias_data39 import ALL


def graph(seed):
    for m in p.METHODS:
        yield job(m,["alias_train39.py",m,seed],p.files(m,seed),pool="gpu",
                  sources=[SRC/x for x in ("alias_flow39.py","alias_features39.py","alias_model39.py","alias_fit_queue39.py")],
                  inputs=[f.manifest(seed),F/"state"/f"pilot_{m}.json",F/"state/split.json",OUT/"state/lawdata.report.json"])


def lock():
    records={}
    curve=[]
    for seed in SEEDS:
        for m in p.METHODS:
            a,x,r=p.files(m,seed)
            meta=read(r)
            assert meta["source"]==fit.source()and meta["spec"]==fit.spec(m,seed)
            assert meta["weight"]==sha(a)and meta["resume"]==sha(x)
            assert meta["updates"]==fit.EPOCHS*fit.STEPS==1536
            state=fit.t.load(x,map_location="cpu",weights_only=True)
            weights=fit.t.load(a,map_location="cpu",weights_only=True)
            assert state["curve"]==meta["curve"] and len(meta["curve"])==fit.EPOCHS
            assert all(fit.t.equal(v,weights[k])for k,v in state["model"].items())
            assert {int(d["step"]) for d in state["opt"]["state"].values()}=={meta["updates"]}
            records[a.stem]=sha(r)
            for i,c in enumerate(meta["curve"]):
                assert c["epoch"]==i+1
                curve.append(dict(method=m,seed=seed,epoch=i+1,seconds=c["elapsed"],train=c["train"][0],
                      parameters=meta["parameters"],**dict(zip(fit.FIELDS,c["valid"],strict=True))))
    assert len(records)==24
    export(F/"report/alias_epochs.csv",curve)
    write(F/"state/fitted.json",dict(weights=records,updates=len(records)*fit.STEPS*fit.EPOCHS,rows=len(curve),
         source=fit.source(),curve=sha(F/"report/alias_epochs.csv")))
    print("fitted",len(records),len(curve))


if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock()
    else:
        seed=int(sys.argv[1])
        assert seed in SEEDS
        run("forcefit"+str(seed),graph(seed),dict(cpu=1,gpu=2),reserve=8800,check="--check"in sys.argv)
