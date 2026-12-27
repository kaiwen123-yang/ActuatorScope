"""Read only the locked learning outcomes. No calibration, review or exam outcome dependency."""
from base39 import *
from jobs39 import job,run
import admission39 as model
from admission39 import TYPES,SEEDS,MATH,R,LOCK,pr,truth

STATIC=[Path(__file__),Path(pr.__file__),Path(truth.__file__),Path(model.d.__file__),
        CODE/"tools/r38/latent_train38.py"]


def graph(test=False):
    inputs=[]if test else [MATH,pr.seal("fit"),truth.seal("fit"),OUT/"state/arrivallabelfit.report.json"]
    for m in TYPES:
        yield job(m,["admission39.py","train",m],[f for s in SEEDS for f in model.files(m,s)],
               sources=STATIC,inputs=inputs,pool="gpu")
    yield job("freeze",["admission39.py","freeze"],[R/"admission_curve.csv",LOCK],
            deps=TYPES,sources=STATIC,inputs=inputs)


def test():
    items=dict(graph(True))
    records=[k for v in items.values()for k in v["outputs"]]
    assert len(records)==len(set(records))==173 and len(items)==20
    assert read(MATH)["source"]==model.source()
    print(len(items),len(records),sum(len(x["deps"]) for x in items.values()),flush=True)


if __name__=="__main__":
    test()
    if "test"not in sys.argv:
        run("admissionfit",graph(),dict(cpu=1,gpu=4),reserve=22700,check="--check"in sys.argv)
