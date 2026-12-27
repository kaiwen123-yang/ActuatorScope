"""Lock all predictions, spawn scoring objects only after the common lock."""
from base39 import *
from jobs39 import run,job
import forecast39 as f
import score39 as s
from forecast39 import P,FROZEN,PAIRS,ak,data
SOURCES=[SRC/p for p in ("forecast39.py","score39.py","forecast_queue39.py","sample39.py","joint39.py","servo39.py")]


def graph():
    inputs=[f.net.MODELS/"locked.json",data.ROOT/"split.json",OUT/"audit/forecast_check.json"]
    # The AK source receipt lives outside r39 and is independently checked by ak.inputs.
    deps=[]
    for m,seed in PAIRS:
        name=f"{m}_{seed}"
        deps.append(name)
        yield job(name,["forecast39.py",m,seed],f.outputs(m,seed),pool="gpu",sources=SOURCES,inputs=inputs)
    yield job("lock",["forecast39.py","lock"],[FROZEN],deps=deps,sources=SOURCES,inputs=inputs)
    yield job("ak",["score39.py","ak"],[P/"readout.json",*[P/f"readout_{k}.npz"for k in f.WAVES],
                  s.REPORT/"ak_trials.csv",s.REPORT/"ak_means.csv"],deps=["lock"],sources=SOURCES)
    checks=[]
    for tag in data.TEST:
        key="actual_"+tag
        yield job(key,["score39.py","truth",tag],[s.path(tag),s.path(tag).with_suffix(".json")],
                  deps=["lock"],sources=SOURCES)
        checks.append("score_"+tag)
        yield job(checks[-1],["score39.py","score",tag],s.files(tag),deps=[key],sources=SOURCES)
    yield job("report",["score39.py","report"],s.outputs(),deps=checks,sources=SOURCES)


def pilot():
    f.setup()
    x=data.data(data.PILOT)
    keep=np.arange(32)
    w=f.subset(f.old.profile(x,3),keep)
    predictions={}
    for m in f.MODELS:
        seed=f.seeds(m)[0]
        net=f.network(m,seed,True)
        predictions[m]=f.predict(m,net,w)
        print("candidate",m,flush=True)
    truth=f.subset(f.old.profile(s.reference(data.PILOT),3),keep)
    h=f.subset(f.old.profile(data.data(data.PILOT,True),3),keep)
    stats={}
    ref=w["ref"].astype("d")
    for m,record in predictions.items():
        fields=s.unroll(record,truth,ref,h)
        assert all(q.shape==(len(keep)//2,)and np.isfinite(q).all()for q in fields.values())
        stats[m]=s.verify(record,truth,ref,fields)
    write(OUT/"audit/forecast_check.json",dict(arms=len(keep),laws=[list(x)for x in f.HELD],
           crosscheck=stats,source=signed(*SOURCES)))
    print("checked",len(stats),max(stats.values()),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:
        pilot()
    else:
        assert read(OUT/"audit/forecast_check.json")["source"]==signed(*SOURCES)
        run("forecast",graph(),dict(cpu=8,gpu=4),check="--check"in sys.argv,reserve=11500)
