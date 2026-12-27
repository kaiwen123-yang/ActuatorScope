"""Fit on old trajectories, freeze all potential decisions, then reveal each new group in order."""
from base39 import *
from jobs39 import job,run
import early_gate39 as gate
import early_features39 as features
import early_run39 as trial
import early_score39 as report
from early_data39 import ALL,TRAIN,PILOT,CHOOSE,REVIEW,TEST,D
STATIC=[SRC/f"early_{m}39.py"for m in ("queue","gate","run","features","data","score")]
STATIC.extend([SRC/f"delayed_{k}39.py"for k in ("run","score","data")])


def graph(test=False):
    prior=[]if test else [OUT/"state/earlyfeatures.report.json",OUT/"state/delayloop.report.json"]
    fitted=[]
    for m in gate.FIT:
        for s in SEEDS:
            key=f"fit_{m}_{s}"
            yield job(key,["early_gate39.py","train",m,s],gate.files(m,s),sources=STATIC,
                    inputs=[]if test else [*prior,*[features.files(k)[1]for k in TRAIN]])
            fitted.append(key)
    yield job("freeze",["early_gate39.py","freeze"],[gate.GATE,report.R/"early_thresholds.csv"],deps=fitted,sources=STATIC)
    names=[]
    for tag in ALL:
        key="schedule_"+tag
        yield job(key,["early_gate39.py",tag],gate.predictions(tag),deps=["freeze"],sources=STATIC,
                  inputs=[]if test else [features.files(tag)[-1]])
        names.append(key)
    yield job("all",["early_run39.py","lock"],[trial.PLAN],deps=names,sources=STATIC)
    def episode(k,after):
        return job("run_"+k,["early_run39.py",k],trial.files(k),deps=[after],pool="gpu",sources=STATIC,inputs=prior)
    yield episode(PILOT,"all")
    yield job("calibrator",["early_score39.py","pilot"],[report.R/"early_proof.json"],deps=["run_"+PILOT],sources=STATIC)
    for tag in CHOOSE:
        yield episode(tag,"calibrator")
    yield job("choose",["early_score39.py","select"],[trial.SELECTION,report.R/"early_selection.csv"],
             deps=["run_"+k for k in CHOOSE],sources=STATIC)
    for tag in REVIEW:
        yield episode(tag,"choose")
    yield job("review",["early_score39.py","review"],[trial.CHECK,report.R/"early_review.csv"],
             deps=["run_"+k for k in REVIEW],sources=STATIC)
    for tag in TEST:
        yield episode(tag,"review")
    result=[report.R/("early_"+m+".csv")for m in ("cells","summary","checks","pairs","routes","burden")]
    yield job("audit",["early_score39.py","report"],[*result,trial.FINAL],deps=["run_"+k for k in TEST],sources=STATIC)


def test():
    g=dict(graph(True))
    paths=[p for r in g.values()for p in r["outputs"]]
    assert len(g)==49 and len(set(paths))==len(paths)==101
    assert len(g["all"]["deps"])==17 and all(g["run_"+k]["deps"]==["review"]for k in TEST)
    # Verify that the first choice simply indexes an existing complete rollout.
    rng=np.random.default_rng(391772)
    x=rng.normal(size=(4,2,128,13))
    index=rng.integers(0,4,size=(2,128))
    other=np.stack([[x[index[k,j],k,j]for j in range(128)]for k in range(2)])
    np.testing.assert_array_equal(trial.combine(x,index),other)
    print(len(g),len(paths),sum(len(v["deps"])for v in g.values()),flush=True)


if __name__=="__main__":
    test()
    if "test"not in sys.argv:
        run("earlyloop",graph(),dict(cpu=4,gpu=3),reserve=19000,check="--check"in sys.argv)
