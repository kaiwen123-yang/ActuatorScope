"""Disjoint actual histories for equal-query control and later sensor revision studies."""
from base39 import *
from jobs39 import job,run
import menu_select39 as pool
import elastic_data39 as previous
import risk_data39 as ancestor
from elastic_data39 import d,phase,u,history,early,past
from menu_select39 import plant,ROOT,R
from phase_data39 import CONDITIONS

TRAIN=tuple(f"motion_fit{q:02d}"for q in range(16))
TEST=tuple(f"motion_check{q:02d}"for q in range(16))
EXTERNAL=tuple(f"follow_check{q:02d}"for q in range(8))
ALL=(*TRAIN,*TEST,*EXTERNAL)
PILOT=d.PILOT
for keys,seed in ((TRAIN,3970100),(TEST,3970200),(EXTERNAL,3970300)):
    for j,k in enumerate(keys):
        assert k not in d.SPEC
        d.SPEC[k]=(seed+j,512,160,"follow" if keys==EXTERNAL else "motion")
        d.KINDS[k]=u.KINDS[j%(2 if keys==TRAIN else 4)]
LIBRARIES=("balanced","original","robust","unweighted")
LOCK=ROOT/"data/records.json"
FIRST=ROOT/"choices/first.json"
REPLY=ROOT/"choices/reply.json"
STATIC=[Path(q.__file__)for q in (pool,plant,d,u,previous,ancestor,phase,history,early,past)]


def source():
    return {**previous.source(),**pool.source(),**signed(__file__,*STATIC)}


def get(k,hidden=False):
    if k not in ALL:
        return previous.get(k,hidden)
    assert read(LOCK)["items"][k]["source"]==sha(d.files(k)[2])
    return d.get(k,hidden)


def calibration(k):
    if k not in ALL:
        return previous.calibration(k)
    a,r=d.calibration(k)
    assert read(LOCK)["items"][k]["fit"]==sha(r)
    assert read(r)==dict(source=d.source(),posterior=sha(a),prior=sha(d.files(k)[0]))
    return load(a)


def params(k,c):
    h=get(k,True)
    return dict(h,z=h["z"][CONDITIONS.index(c)])


def menu_ids(name):
    assert name in LIBRARIES
    q=read(pool.PICK)
    assert q["source"]==pool.source()
    ids=list(range(17))if name=="original"else q["chosen"][name]
    assert len(set(ids))==len(ids)==17 and ids[0]==0
    return ids


def menu(goal,name):
    return pool.library(goal,menu_ids(name))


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
    for k in previous.FRESH:
        v=previous.get(k)
        insert(v["cmd"],v["packet"])
    assert len(seen)==329504
    items={}
    for k in ALL:
        v=d.get(k)
        insert(v["cmd"],v["packet"])
        a,r=d.calibration(k)
        assert read(r)==dict(source=d.source(),posterior=sha(a),prior=sha(d.files(k)[0]))
        items[k]=dict(seed=d.SPEC[k][0],program=d.KINDS[k],source=sha(d.files(k)[-1]),fit=sha(r))
    assert len(seen)==349984
    write(LOCK,dict(source=source(),initial=329504,now=len(seen),items=items,prior=sha(previous.LOCK),
             library=sha(pool.PICK),candidates={s:menu_ids(s)for s in LIBRARIES}))
    print(len(seen),flush=True)


def graph():
    for k in ALL:
        yield job(k,["menu_data39.py","make",k],d.files(k),inputs=[previous.LOCK,pool.PICK],sources=STATIC)
        yield job("fit_"+k,["menu_data39.py","fit",k],d.calibration(k),deps=[k],pool="gpu",sources=STATIC)
    yield job("seal",["menu_data39.py","census"],[LOCK],deps=["fit_"+k for k in ALL],
                inputs=[previous.LOCK,pool.PICK],sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        run("motionroots",graph(),dict(cpu=5,gpu=3),reserve=27500,check="--check"in sys.argv)
    elif op=="census":
        census()
    else:
        assert sys.argv[2]in ALL
        {"make":d.make,"fit":d.fit}[op](sys.argv[2])
