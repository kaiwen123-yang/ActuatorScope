"""Run each A stage only after its prospectively selected controls have been committed."""
from base39 import *
from jobs39 import run,job
import probe_score39 as score
from probe_score39 import TAGS,KIND,ROOT,sim,screen,learner

SCRIPTS=[SRC/f"probe_{k}39.py"for k in ("data","screen","online","truth","score","queue")]


def graph(dry=False):
    inputs=[] if dry else [ROOT/"split.json",ROOT/"pilot.json",screen.core.MODELS/"locked.json"]
    first=[]
    for tag in TAGS:
        q="first_"+tag
        first.append(q)
        yield job(q,["probe_screen39.py",tag],screen.outputs(tag),pool="gpu",sources=SCRIPTS,inputs=inputs)
    yield job("prefix",["probe_screen39.py","lock"],[screen.SCREEN/"locked.json"],deps=first,sources=SCRIPTS)
    second=[]
    for tag in TAGS:
        for kind in KIND:
            key=tag+"_"+kind
            yield job("obs_"+key,["probe_truth39.py","observe",tag,kind],[sim.file(tag,kind,"observed")],
                      deps=["prefix"],sources=SCRIPTS)
            f=learner.file(tag,kind)
            second.append("next_"+key)
            yield job("next_"+key,["probe_online39.py",tag,kind],[f,f.with_suffix(".json")],
                      pool="gpu",deps=["obs_"+key],sources=SCRIPTS)
    yield job("suffix",["probe_online39.py","lock"],[learner.DECISION/"locked.json"],deps=second,sources=SCRIPTS)
    for tag in TAGS:
        for kind in KIND:
            yield job("execute_"+tag+"_"+kind,["probe_truth39.py",tag,kind],sim.targets(tag,kind),
                      deps=["suffix"],sources=SCRIPTS)


def totals():
    upstream=[ROOT/"split.json",OUT/"state/active.report.json",score.C/"review.json",score.C/"selected.json"]
    return [job("results",["probe_score39.py"],score.outputs(),inputs=upstream,sources=SCRIPTS)]


if __name__=="__main__":
    if "test"in sys.argv:
        g=list(graph(True))
        known=set()
        for k,v in g:
            assert set(v["deps"])<=known and k not in known
            known.add(k)
        assert len(known)==58
        print("graph",len(g),sum(len(v["outputs"])for k,v in g),sum(len(v["deps"])for k,v in g))
    elif "totals"in sys.argv:
        run("active_scores",totals(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
    else:
        assert read(ROOT/"pilot.json")["source"]==learner.sources()
        run("active",graph(),dict(cpu=6,gpu=2),reserve=10500,check="--check"in sys.argv)
