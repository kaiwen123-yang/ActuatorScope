"""Late-cue action study. Old learning/calibration recordings, disjoint new evaluation roots."""
from base39 import *
from jobs39 import job,run
import phase_screen39 as bank
import prepare_data39 as d
import prepare_predict39 as model
from prepare_data39 import history,early,past,u,TRAIN,CAL,PILOT,CONDITIONS

ROOT=bank.ROOT/"policy"
for q in ("first","body","flow","fit","before","after","truth","check","report","temp"):
    (ROOT/q).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
TEST=tuple(f"phase_exam{i}"for i in range(8))
for j,tag in enumerate(TEST):
    assert tag not in d.SPEC
    d.SPEC[tag]=(3940100+j,512,160,"phase")
    d.KINDS[tag]=u.KINDS[j%4]
CASES=("lead","local","pulse","delay")
MEMBERS={"lead":("arrival","before","static","nodiff","blindphysics"),
         "local":("arrival",),"pulse":("arrival",),"delay":("arrival",)}
VARIANTS=[(name,m)for name in CASES for m in MEMBERS[name]]
ROUTES=tuple((name,m)for name,m in VARIANTS if m in model.VARIANTS)
assert len(ROUTES)==6 and len(VARIANTS)==8
HEAD=ROOT/"first/initial.json"
FIRST=ROOT/"before/locked.json"
AFTER=ROOT/"after/locked.json"
STATIC=[Path(q.__file__)for q in (bank,d,model,history)]


def source():
    return {**bank.source(),**signed(__file__,*STATIC)}


def get(tag,hidden=False):
    assert tag in (PILOT,*TRAIN,*CAL,*TEST)
    return d.get(tag,hidden)


def calibration(tag):
    if tag not in TEST:
        return d.calibrated(tag)
    a,r=d.calibration(tag)
    assert read(r)==dict(source=d.source(),posterior=sha(a),prior=sha(d.files(tag)[0]))
    assert sha(r)==read(HEAD)["items"][tag]["fit"]
    return load(a)


def pulse(name):
    assert name in CASES
    return d.ACTIONS*(1. if name=="pulse"else .5)


def candidate(goal,name):
    assert name in CASES
    a=bank.responses(goal,"local"if name=="local"else "lead")
    assert not a[:,:,0].any()and not a[:,:,:,0].any()
    assert abs(a).max()<=.0120001
    return a


def plant(tag,name,condition):
    hidden=get(tag,True)
    z=hidden["z"][CONDITIONS.index(condition)].copy()
    if name=="delay" and condition!="none":
        delays=bank.delays(tag,len(z))
        z[...,15]=z[...,0]
        z[...,22]=delays
    return dict(**{k:v for k,v in hidden.items()if k!="z"},z=z)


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
    items={}
    for k in TEST:
        v=get(k)
        insert(v["cmd"],v["packet"])
        a,r=d.calibration(k)
        assert read(r)==dict(source=d.source(),posterior=sha(a),prior=sha(d.files(k)[0]))
        items[k]=dict(seed=d.SPEC[k][0],program=d.KINDS[k],raw=sha(d.files(k)[-1]),fit=sha(r))
        for test in CASES:
            c=candidate(v["options"],test)
            if test!="local":
                np.testing.assert_allclose(c[:,0],-c[:,1],atol=1.e-7,rtol=0.)
            for scenario in CONDITIONS:
                h=plant(k,test,scenario)
                assert h["z"].shape==(512,2,31)
                if scenario=="none":
                    np.testing.assert_array_equal(h["z"][:,0],h["z"][:,1])
                else:
                    at=168 if scenario=="late"else 160
                    assert (h["z"][...,16]==at).all()
    assert len(seen)==315168
    write(HEAD,dict(source=source(),initial=311072,now=len(seen),items=items))
    print(len(seen),flush=True)


def graph():
    for k in TEST:
        yield job(k,["phase_data39.py","make",k],d.files(k),sources=STATIC,inputs=[d.LOCK])
        yield job("fit_"+k,["phase_data39.py","fit",k],d.calibration(k),sources=STATIC,deps=[k],pool="gpu")
    yield job("isolate",["phase_data39.py","census"],[HEAD],sources=STATIC,inputs=[d.SPLIT],
        deps=["fit_"+k for k in TEST])


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        run("phaseinitial",graph(),dict(cpu=3,gpu=2),reserve=22500,check="--check"in sys.argv)
    elif op=="make":
        assert sys.argv[2]in TEST
        d.make(sys.argv[2])
    elif op=="fit":
        assert sys.argv[2]in TEST
        d.fit(sys.argv[2])
    elif op=="test":
        v=get(PILOT)
        for name in CASES:
            c=candidate(v["options"],name)
            print(name,c.shape,abs(c).max())
            for scenario in CONDITIONS:
                assert plant(PILOT,name,scenario)["z"].shape==(64,2,31)
        print(len(dict(graph())))
    else:
        assert op=="census"
        census()
