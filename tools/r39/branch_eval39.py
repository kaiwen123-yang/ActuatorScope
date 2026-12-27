"""Separate ability to predict a response, conditional mechanism, and closed execution."""
from base39 import *
from jobs39 import job,run
import branch_predict39 as predictor
import branch_truth39 as teacher
import branch_score39 as report
from branch_data39 import ROOT,TEST,FEATURES

STATIC=[SRC/("branch"+extra+"39.py")for extra in ("","_train","_data","_predict","_truth","_score","_eval")]
STATIC.extend([SRC/"step_layer39.py",SRC/"alias_model39.py",SRC/"alias_score39.py",SRC/"replay_path39.py"])


def graph(layout=False):
    before=[] if layout else [predictor.fit.LOCK,FEATURES,ROOT/"report/branch_score_pilot.json",
          ROOT/"report/branch_forecast_pilot.json",OUT/"state/branchfit.report.json",OUT/"state/branchdata.report.json"]
    order=[]
    for m in predictor.OPTIONS:
        for s in SEEDS:
            name=m+"_"+str(s)
            order.append(name)
            yield job(name,["branch_predict39.py",m,s],predictor.paths(m,s),
                       sources=STATIC,inputs=before,pool="gpu")
    yield job("frozen",["branch_predict39.py","lock"],[predictor.LOCK],deps=order,sources=STATIC)
    score=[]
    for tag in TEST:
        yield job(tag,["branch_truth39.py",tag],teacher.files(tag),deps=["frozen"],sources=STATIC)
        key="score_"+tag
        yield job(key,["branch_score39.py",tag],report.lines(tag),deps=[tag],sources=STATIC)
        score.append(key)
    output=[report.R/("branch_"+v+".csv")for v in ("means","tests","given","original","mixed")]
    yield job("collect",["branch_score39.py","summary"],[*output,report.R/"branch_checked.json"],
           deps=score,sources=STATIC)


def test():
    g=dict(graph(True))
    assert len(g)==63
    paths=[p for row in g.values()for p in row["outputs"]]
    assert len(paths)==len(set(paths))==452
    assert len(g["frozen"]["deps"])==45
    assert all(g[t]["deps"]==["frozen"]for t in TEST)
    print(len(g),len(paths),sum(len(r["deps"])for r in g.values()),flush=True)


if __name__=="__main__":
    test()
    if "test"not in sys.argv:
        run("brancheval",graph(),dict(cpu=5,gpu=4),reserve=17000,check="--check"in sys.argv)
