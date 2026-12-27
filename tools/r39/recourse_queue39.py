"""Repeated-control experiment. T is read-only training material; two separate locks for new outcomes."""
from base39 import *
from jobs39 import job,run
import recourse_data39 as d
import recourse_plant39 as sim
import recourse_choice39 as select
import recourse_score39 as metrics
import recourse_policy39 as actor
from recourse_data39 import Y,TRAIN,TEST

STATIC=[SRC/("recourse_"+k+"39.py")for k in ("data","plant","policy","choice","score","queue")]
STATIC.extend([SRC/"branch39.py",SRC/"branch_train39.py",SRC/"step_layer39.py",SRC/"dual_value39.py"])


def graph(layout=False):
    ready=[]if layout else [d.READY,actor.trained.LOCK,OUT/"state/branchfit.report.json",
          OUT/"state/recoursehistory.report.json",OUT/"state/recourseinputs.report.json",
          Y/"report/recourse_pilot.json",Y/"report/recourse_score_pilot.json"]
    def item(key,cmd,files,parents=(),pool="cpu",external=()):
        return job(key,cmd,files,deps=parents,pool=pool,sources=STATIC,
                    inputs=[]if layout else [*ready,*external])
    def outcomes(tag,stage):
        return [f for m in actor.METHODS for f in actor.files(tag,m,stage)]
    training=[]
    for tag in (*TRAIN,*TEST):
        yield item("before_"+tag,["recourse_policy39.py","first",tag],outcomes(tag,"first"),
               pool="gpu",external=[d.representations(tag,"input")[1]])
        if tag in TRAIN:
            key="from_"+tag
            yield item(key,["recourse_policy39.py","post",tag],outcomes(tag,"post"),["before_"+tag],"gpu",
                     [d.representations(tag,"post")[1],sim.paths(tag)[1]])
            training.append(key)
    estimates=[]
    for m in actor.METHODS:
        yield item("fit_"+m,["recourse_choice39.py","fit",m],select.files(m),training)
        estimates.append("fit_"+m)
    commitments=[]
    for tag in TEST:
        key="prefix_"+tag
        yield item(key,["recourse_choice39.py","choose",tag],select.selections(tag),["before_"+tag,*estimates])
        commitments.append(key)
    yield item("commit",["recourse_choice39.py","first"],[d.FIRST],commitments)
    updated=[]
    for tag in TEST:
        yield item("receive_"+tag,["recourse_plant39.py","prefix",tag],sim.files(tag),["commit"])
        yield item("motion_"+tag,["recourse_plant39.py","update",tag],d.representations(tag,"post"),
                   ["receive_"+tag],"gpu")
        key="after_"+tag
        yield item(key,["recourse_policy39.py","post",tag],outcomes(tag,"post"),["motion_"+tag],"gpu")
        updated.append(key)
    yield item("confirm",["recourse_choice39.py","second"],[d.LATER],updated)
    totals=[]
    for tag in TEST:
        yield item("run_"+tag,["recourse_plant39.py","score",tag],sim.paths(tag),["confirm"])
        yield item("stats_"+tag,["recourse_score39.py",tag],metrics.files(tag),["run_"+tag])
        totals.append("stats_"+tag)
    yield item("totals",["recourse_score39.py","summary"],
       [Y/"report"/("recourse_"+k)for k in ("original.csv","mixed.csv","pairs.csv","summary.csv","burden.csv","review.json")],totals)


def check():
    g=dict(graph(True))
    assert len(g)==201 and len(g["commit"]["deps"])==len(g["confirm"]["deps"])==len(TEST)==24
    def ancestors(start):
        pending=[start]
        found=set()
        while pending:
            for k in g[pending.pop()]["deps"]:
                if k not in found:
                    found.add(k)
                    pending.append(k)
        return found
    for t in TEST:
        a=ancestors("receive_"+t)
        assert "commit"in a and "confirm"not in a and all("prefix_"+q in a for q in TEST)
        assert not any(x.startswith(("receive_","run_","stats_","after_"))for x in a)
        b=ancestors("run_"+t)
        assert "confirm"in b and all("after_"+q in b for q in TEST)
        assert not any(x.startswith(("run_","stats_"))for x in b)
    files=[p for _,obj in g.items()for p in obj["outputs"]]
    assert len(files)==len(set(files))==1172
    print(len(g),sum(len(obj["deps"])for obj in g.values()),len(files),flush=True)


if __name__=="__main__":
    check()
    if "test"not in sys.argv:
        run("recourse",graph(),dict(cpu=4,gpu=3),reserve=25000,check="--check"in sys.argv)
