"""Finite observer training, forecast lock, then dev label access in a separate scoring pass."""
from base39 import *
from jobs39 import job,run
import instant_fit39 as f
from instant_fit39 import ROOT,SET,CHECK,R,LOCK,PRED,slug,files,held

PILOT=ROOT/"proof/instant_pilot.json"
SOURCE=[Path(f.d.__file__),Path(f.d.flow.__file__),Path(__file__),CODE/"tools/r38/core38.py"]


def graph():
    inputs=[CHECK,OUT/"state/instantinput.report.json",f.HIST]
    yield job("pilot",["instant_fit39.py","pilot"],[PILOT],pool="gpu",sources=SOURCE,inputs=inputs)
    for m,s in SET:
        yield job("fit_"+slug(m,s),["instant_fit39.py","fit",m,s],files(m,s),deps=["pilot"],
                  pool="gpu"if s else "cpu",sources=SOURCE,inputs=inputs)
    yield job("lock",["instant_fit39.py","freeze"],[LOCK,R/"instant_epochs.csv"],
              deps=["fit_"+slug(m,s) for m,s in SET],sources=SOURCE)
    for m,s in SET:
        yield job("infer_"+slug(m,s),["instant_fit39.py","infer",m,s],held(m,s),deps=["lock"],
                  pool="gpu"if s else "cpu",sources=SOURCE,inputs=inputs)
    yield job("held",["instant_fit39.py","bind"],[PRED],deps=["infer_"+slug(m,s) for m,s in SET],sources=SOURCE)


def test():
    g=dict(graph())
    files=[x for k in g for x in g[k]["outputs"]]
    assert len(g)==43 and len(files)==len(set(files))==104
    assert all(g[n]["deps"]==["lock"] for n in g if n.startswith("infer_"))
    print(len(g),sum(len(a["deps"])for a in g.values()),len(files),flush=True)


if __name__=="__main__":
    test()
    if "test" not in sys.argv:
        run("instantfit",graph(),dict(cpu=2,gpu=5),reserve=18500,check="--check"in sys.argv)
