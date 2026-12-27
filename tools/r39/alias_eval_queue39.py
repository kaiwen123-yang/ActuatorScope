"""Twenty-seven forecasts first. Four independent suffix labels after lock. Conditional evaluation."""
from base39 import *
import alias_predict39 as p
import alias_score39 as score
from jobs39 import job,run

STATIC=[SRC/("alias_"+s+"39.py")for s in ("predict","model","score","labels","audit","eval_queue","data","features","flow")]


def graph(trial=False):
    deps=[]
    for m,s in p.PAIRS:
        key=f"{m}_{s}"
        deps.append(key)
        selected=[] if trial else [p.F/"state/fitted.json",p.features.manifest(s)]
        yield job(key,["alias_predict39.py",m,s],p.files(m,s),sources=STATIC,pool="gpu",inputs=selected)
    yield job("seal",["alias_predict39.py","lock"],[p.LOCK],deps=deps,sources=STATIC)
    for tag in p.TEST:
        yield job(tag,["alias_labels39.py",tag],p.labels.paths(tag),deps=["seal"],sources=STATIC)
    yield job("score",["alias_score39.py"],score.outputs(),deps=p.TEST,sources=STATIC)


if __name__=="__main__":
    if "test"in sys.argv:
        g=list(graph(True))
        assert len(g)==33
        print(len(g),sum(len(item["deps"])for key,item in g),sum(len(item["outputs"])for key,item in g))
    else:
        run("lawtest",graph(),dict(cpu=4,gpu=2),reserve=8000,check="--check"in sys.argv)
