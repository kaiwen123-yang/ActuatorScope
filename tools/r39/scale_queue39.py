"""All six controllers commit to actions before any future costs are generated."""
from base39 import *
from jobs39 import job,run
from scale_input39 import SPLIT
import scale_data39 as data
import scale_decide39 as plan
import scale_execute39 as actual
import scale_score39 as score
import torque_goal39 as goal
import torque_score39 as control
from scale_decide39 import METHODS,TEST,LOCK

STATIC=[SRC/("scale_"+k+"39.py")for k in ("data","input","decide","execute","score","queue")]+[SRC/"torque_goal39.py",SRC/"torque_score39.py"]


def graph(test=False):
    preparation=[]if test else [SPLIT,OUT/"state/scaledata.report.json",plan.core.MODELS/"locked.json",
                                 score.R/"pilot_scale_check.json",score.R/"pilot_target_check.json"]
    before=[]
    for tag in TEST:
        common=[]if test else [record(tag)[-1]for record in (data.inputs,data.calibrated,data.anchors)]
        for method in METHODS:
            key=tag+"_"+method
            before.append(key)
            yield job(key,["scale_decide39.py",tag,method],plan.paths(tag,method),inputs=[*preparation,*common],
                      pool="gpu",sources=STATIC)
    yield job("seal",["scale_decide39.py","lock"],[LOCK],deps=before,sources=STATIC)
    bids=[]
    for tag in TEST:
        key="targets_"+tag
        bids.append(key)
        yield job(key,["torque_goal39.py",tag],goal.paths(tag),deps=["seal"],sources=STATIC)
    yield job("targetlock",["torque_goal39.py","lock"],[goal.LOCK],deps=bids,sources=STATIC)
    for tag in TEST:
        yield job(tag,["scale_execute39.py",tag],actual.files(tag),deps=["targetlock"],sources=STATIC)
    played=[]
    for tag in TEST:
        key="torque_"+tag
        played.append(key)
        yield job(key,["torque_score39.py",tag],control.files(tag),deps=[tag],sources=STATIC)
    extra=[score.R/("target_"+q)for q in ("means.csv","pairs.csv","cells.csv","value.csv","check.json")]
    yield job("torque",["torque_score39.py","all"],extra,deps=played,sources=STATIC)
    tables=[score.R/("scale_"+key+".csv")for key in score.TABLES]
    yield job("report",["scale_score39.py","full"],[*tables,score.R/"scale_check.json"],deps=TEST,sources=STATIC)


if __name__=="__main__":
    if "test"in sys.argv:
        g=dict(graph(True))
        assert len(g)==76 and len(g["seal"]["deps"])==48
        assert all(g[k]["deps"]==["targetlock"]for k in TEST)
        assert len(g["targetlock"]["deps"])==8
        paths=[p for q in g.values()for p in q["outputs"]]
        assert len(set(paths))==len(paths)==168
        print(len(g),sum(len(q["deps"])for q in g.values()),len(paths))
    else:
        run("scalecheck",graph(),dict(cpu=4,gpu=2),reserve=14000,check="--check"in sys.argv)
