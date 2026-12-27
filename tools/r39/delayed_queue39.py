"""Only the frozen subset may run on the four review groups. Hold all scoring behind their audit."""
from base39 import *
from jobs39 import job,run
import delayed_run39 as runner
import delayed_score39 as report
from delayed_data39 import TEST,CAL,D,LOCK
from delayed_run39 import CANDIDATES,MAIN,CHOOSE,REVIEW,code

STATIC=[SRC/(k+"39.py")for k in ("delayed_data","delayed_queue","delayed_run","delayed_score",
        "loop","online","joint","control_score")]


def graph(layout=False):
    inputs=[]if layout else [LOCK,OUT/"state/delaydata.report.json",runner.core.MODELS/"locked.json",
              D/"report/delay_pilot.json"]
    def trial(stage,name,tags,dependencies):
        key=stage+"_"+name+"_"+tags[0]
        return job(key,["delayed_run39.py",stage,name,*tags],
          [f for tag in tags for f in runner.files(stage,name,tag)],pool="gpu",sources=STATIC,inputs=inputs,deps=dependencies)
    keys=[]
    for control in CANDIDATES:
        unit=trial("select",code(control),CAL[:4],[])
        keys.append(unit[0])
        yield unit
    yield job("freeze",["delayed_score39.py","select"],[CHOOSE,report.R/"delay_selection.csv"],deps=keys,sources=STATIC)
    readback=trial("review","selected",CAL[4:],["freeze"])
    yield readback
    yield job("verify",["delayed_score39.py","review"],[REVIEW,report.R/"delay_review.csv"],
            deps=[readback[0]],sources=STATIC)
    held=[]
    for name in MAIN:
        for j in (0,4):
            out=trial("loop",name,TEST[j:j+4],["verify"])
            held.append(out[0])
            yield out
    files=[report.R/("delay_"+s+".csv")for s in ("cells","summary","pairs","clock","burden","checks")]
    yield job("conclusion",["delayed_score39.py","report"],[*files,report.R/"delay_results.json"],
              deps=held,sources=STATIC)


def check():
    g=dict(graph(True))
    paths=[p for v in g.values()for p in v["outputs"]]
    assert len(g)==60 and len(set(paths))==len(paths)==467
    assert all(v["deps"]==["verify"]for k,v in g.items()if k.startswith("loop_"))
    for n in (0,40,220,512):
        for errors in (0,n//12,n//3,n):
            z=np.zeros((2,1024,13))
            flag=np.zeros((2,1024),bool)
            flag[1,:2*n:2]=True
            z[1,:2*errors:2,1]=.01
            h=np.zeros((2,1024,4))
            check=report.test(dict(change=z,active=flag,choice=h,paid=h),.05/224.)
            assert (check["triggers"],check["failures"])==(n,errors)
    print("checked",len(g),len(paths),sum(len(k["deps"])for k in g.values()),flush=True)


if __name__=="__main__":
    check()
    if "test"not in sys.argv:
        run("delayloop",graph(),dict(cpu=1,gpu=4),reserve=22000,check="--check"in sys.argv)
