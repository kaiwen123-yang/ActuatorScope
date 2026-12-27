"""One disjoint registry for impedance inference and the separate sustained-risk follow-up."""
from base39 import *
from jobs39 import job,run
import elastic_plant39 as plant
import elastic_step39 as dyn
import phase_data39 as phase
from phase_data39 import history,early,past,u,d
from elastic_plant39 import ROOT,R
from prepare_data39 import TRAIN,CAL,PILOT

LEARN=tuple(f"elastic_fit{i}"for i in range(8))
TEST=tuple(f"elastic_check{i}"for i in range(8))
DEV=tuple(f"risk_cal{i}"for i in range(4))
EXAM=tuple(f"risk_check{i}"for i in range(8))
FRESH=(*LEARN,*TEST,*DEV,*EXAM)
for tags,base in ((LEARN,3963000),(TEST,3963100),(DEV,3963200),(EXAM,3963300)):
    for j,k in enumerate(tags):
        assert k not in d.SPEC
        d.SPEC[k]=(base+j,512,160,"elastic"if tags in (LEARN,TEST)else "risk")
        d.KINDS[k]=u.KINDS[j%(2 if tags==LEARN else 4)]
LOCK=ROOT/"roots/initial.json"
STATIC=[Path(q.__file__)for q in (plant,phase,d,history,early,past,u,dyn)]


def source():
    return {**plant.source(),**dyn.source(),**signed(__file__,*STATIC)}


def get(k,hidden=False):
    if k in FRESH:
        assert read(LOCK)["items"][k]["data"]==sha(d.files(k)[-1])
        return d.get(k,hidden)
    return phase.get(k,hidden)


def calibration(k):
    if k not in FRESH:
        return phase.calibration(k)
    a,r=d.calibration(k)
    assert read(r)==dict(source=d.source(),posterior=sha(a),prior=sha(d.files(k)[0]))
    assert sha(r)==read(LOCK)["items"][k]["fit"]
    return load(a)


def census():
    seen,insert=past.census.census()
    for k in past.units.ALL:
        a=past.units.get(k)
        insert(a["cmd"],a["packet"][:,0])
    for k in past.branch.ALL:
        a=past.branch.get(k)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for k in (past.previous.PILOT,*past.previous.TEST):
        a=past.previous.get(k)
        insert(a["cmd"][::2],a["packet"][::2])
    for k in (*past.ALL,*early.ALL):
        a=past.get(k)if k in past.ALL else early.get(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in history.d.ROOTS:
        a=history.d.get(history.d.SETS[k][0])
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for k in history.SETS:
        a=history.get(history.SETS[k][0])
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    for k in d.TAGS:
        a=d.get(k)
        insert(a["cmd"],a["packet"])
    assert len(seen)==311072
    for k in phase.TEST:
        v=phase.get(k)
        insert(v["cmd"],v["packet"])
    assert len(seen)==315168
    items={}
    for k in FRESH:
        v=d.get(k)
        insert(v["cmd"],v["packet"])
        a,r=d.calibration(k)
        assert read(r)==dict(source=d.source(),posterior=sha(a),prior=sha(d.files(k)[0]))
        items[k]=dict(seed=d.SPEC[k][0],program=d.KINDS[k],data=sha(d.files(k)[-1]),fit=sha(r))
        if k in (*LEARN,*TEST):
            hidden=d.get(k,True)
            for shifted in (False,True):
                z=plant.parameters(k,hidden,shifted)
                np.testing.assert_array_equal(z[:,0:2,23],z[:,2:4,23])
                assert (z[:,4,23]==0.).all()
                assert (z[:,:,0]==z[:,:,15]).all()
                assert np.all((z[:,0,23]>=.4)&(z[:,0,23]<=1.6))
                assert np.all((z[:,1,23]>=5.)&(z[:,1,23]<=8.))
    assert len(seen)==329504
    write(LOCK,dict(source=source(),original=315168,now=len(seen),items=items))
    print(len(seen),flush=True)


def graph():
    for k in FRESH:
        yield job(k,["elastic_data39.py","make",k],d.files(k),inputs=[d.LOCK,phase.HEAD],sources=STATIC)
        yield job("fit_"+k,["elastic_data39.py","fit",k],d.calibration(k),deps=[k],pool="gpu",sources=STATIC)
    yield job("isolated",["elastic_data39.py","census"],[LOCK],deps=["fit_"+k for k in FRESH],
                sources=STATIC,inputs=[d.SPLIT,phase.HEAD,dyn.MATH])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        run("elasticroots",graph(),dict(cpu=4,gpu=3),reserve=24000,check="--check"in sys.argv)
    elif cmd=="census":
        census()
    else:
        assert sys.argv[2]in FRESH
        {"make":d.make,"fit":d.fit}[cmd](sys.argv[2])
