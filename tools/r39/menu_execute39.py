"""Causal closed-loop label generator for four preselected 17-action libraries."""
from base39 import *
from jobs39 import job,run
import menu_data39 as data
import menu_predict39 as prior
import prepare_learn39 as legacy
from menu_data39 import ROOT,R,PILOT,TRAIN,TEST,d,u,pool,plant,CONDITIONS,LIBRARIES,FIRST,REPLY
from feedback_screen39 import actual_cost

STATIC=[Path(q.__file__)for q in (data,prior,pool,plant,d,u,legacy)]
CHECK=R/"motion_plant_pilot.json"
FIT=ROOT/"sim/trained.json"
READY=ROOT/"sim/received.json"
TESTED=ROOT/"sim/tested.json"
STAGES=dict(teach=FIT,receive=READY,final=TESTED)
HELD=[(k,c)for k in TEST for c in CONDITIONS]


def source():
    return {**data.source(),**signed(__file__,*STATIC)}


def union():
    options=list(dict.fromkeys(j for m in LIBRARIES for j in data.menu_ids(m)))
    assert options[0]==0 and 17<=len(options)<=65
    return options


def indices(m):
    idx=union()
    return [idx.index(i)for i in data.menu_ids(m)]


def files(k,c,stage):
    f=ROOT/"sim"/(k+"_"+c+"_"+stage+".npz")
    return f,f.with_suffix(".json")


def actions_file(k,c):
    return ROOT/"choices"/("chosen_"+k+"_"+c+".npz")


def initial(k,c):
    v=data.get(k)
    h=data.params(k,c)
    return v,h,plant.prepare(k,v,h,"original")


def teach(k):
    assert k in (*TRAIN,PILOT)
    v,h,first=initial(k,"early")
    price,_=plant.run(d.KINDS[k],h,first,v["options"],*pool.library(v["options"],union()))
    _,_,gain,hit,harm,_=actual_cost(price)
    learn=np.stack((.5*gain,.5*np.where(hit,0.,gain),hit,harm),-1).astype("f")
    assert not learn[:,0,:,:,0].any()
    f,r=files(k,"early","teach")
    save(f,supervision=learn)
    write(r,dict(source=source(),tag=k,count=gain.size,inputs=sha(d.files(k)[2]),labels=sha(f)))


def target(k,library):
    f,r=files(k,"early","teach")
    if k!=PILOT:
        assert read(FIT)["items"][r.name]==sha(r)
    assert read(r)["source"]==source()and read(r)["labels"]==sha(f)
    return load(f)["supervision"][...,indices(library),:]


def issue(k):
    assert k in TEST and k in read(FIRST)["groups"] and read(FIRST)["prediction"]==sha(prior.LOCK)
    for c in CONDITIONS:
        v,h,first=initial(k,c)
        f,r=files(k,c,"receive")
        if c in ("none","late"):
            for x in first.values():
                np.testing.assert_array_equal(x[:,:,0],x[:,:,1])
        save(f,**first)
        write(r,dict(source=source(),tag=k,stage=c,inputs=sha(FIRST),record=sha(f)))
    assert sha(files(k,"none","receive")[0])==sha(files(k,"late","receive")[0])


def prefix(k,c,only=True):
    f,r=files(k,c,"receive")
    assert read(READY)["items"][r.name]==sha(r)
    assert read(r)==dict(source=source(),tag=k,stage=c,inputs=sha(FIRST),record=sha(f))
    return load(f,"sensor")["sensor"]if only else load(f)


def choice(k,c):
    f=actions_file(k,c)
    assert read(REPLY)["groups"][k+"_"+c]==sha(f)and read(REPLY)["first"]==sha(FIRST)
    return load(f)


def final(k,c):
    chosen=choice(k,c)
    v=data.get(k)
    h=data.params(k,c)
    first=prefix(k,c,False)
    n=len(v["cmd"])
    active=chosen["prefix"][:,0]
    indices0=chosen["union"][:,0]
    allcost=[]
    trace=[]
    signs=np.arange(2)[None,:,None]
    arms=np.arange(2)[None,None,:]
    for begin in range(0,n,64):
        ix=slice(begin,begin+64)
        cut=lambda a:{j:z[ix]for j,z in a.items()}
        goal=v["options"][ix]
        price,signals=plant.run(d.KINDS[k],cut(h),cut(first),goal,*pool.library(goal,union()),detail=True)
        reached=signals[np.arange(len(goal))[:,None,None],active[ix,None,None],signs,arms,indices0[ix]]
        trace.append(reached)
        allcost.append(price)
    price=np.concatenate(allcost)
    if c=="none":
        np.testing.assert_array_equal(price[:,:,:,0],price[:,:,:,1])
    f,r=files(k,c,"final")
    save(f,price=price,active=np.concatenate(trace))
    write(r,dict(source=source(),tag=k,stage=c,decision=sha(REPLY),prefix=sha(files(k,c,"receive")[1]),
         cost=sha(f),count=int(np.prod(price.shape[:-1]))))


def prices(k,c):
    f,r=files(k,c,"final")
    assert read(TESTED)["items"][r.name]==sha(r)
    x=read(r)
    assert x["cost"]==sha(f)and x["decision"]==sha(REPLY)and x["source"]==source()
    return load(f)


def pilot():
    k=PILOT
    teach(k)
    v,h,first=initial(k,"early")
    cut=lambda a:{j:z[:4]for j,z in a.items()}
    goal=v["options"][:4]
    costs,out=plant.run(d.KINDS[k],cut(h),cut(first),goal,*pool.library(goal,union()),detail=True)
    gaps={}
    for m in LIBRARIES:
        x,y=plant.replay(d.KINDS[k],cut(h),cut(first),goal,*data.menu(goal,m))
        z=costs[...,indices(m),:]
        np.testing.assert_array_equal(out[:,:,:,:,indices(m),:,:4],y[...,:4])
        err=float(abs(x-z).max())
        assert err<1.e-9
        np.testing.assert_array_equal(target(k,m)[:4],legacy.label(z))
        gaps[m]=err
    write(CHECK,dict(source=source(),fixture=sha(files(k,"early","teach")[1]),gaps=gaps,
           union=union(),separate=68))
    print(len(union()),gaps,flush=True)


def seal(stage):
    items={}
    count=0
    for k,c in ([(k,"early")for k in TRAIN]if stage=="teach"else HELD):
        f,r=files(k,c,stage)
        q=read(r)
        assert q["source"]==source()and q["tag"]==k
        assert q[dict(teach="labels",receive="record",final="cost")[stage]]==sha(f)
        if stage=="final":
            assert q["decision"]==sha(REPLY)and q["prefix"]==sha(files(k,c,"receive")[1])
        if stage=="receive":
            assert q["inputs"]==sha(FIRST)
        items[r.name]=sha(r)
        count+=q.get("count",0)
    assert count==dict(teach=8192,receive=0,final=8192*4)[stage]*28*len(union())
    write(STAGES[stage],dict(source=source(),stage=stage,items=items,count=count,union=union()))
    print(stage,count,flush=True)


def graph(stage):
    keys=[]
    if stage=="teach":
        for k in TRAIN:
            yield job(k,["menu_execute39.py","teach",k],files(k,"early","teach"),pool="gpu",
                inputs=[CHECK,data.LOCK,pool.PICK,d.files(k)[2]],sources=STATIC)
            keys.append(k)
    elif stage=="receive":
        for k in TEST:
            yield job(k,["menu_execute39.py","issue",k],[f for c in CONDITIONS for f in files(k,c,"receive")],
                inputs=[CHECK,FIRST,d.files(k)[2]],sources=STATIC)
            keys.append(k)
    else:
        assert stage=="final"
        for k,c in HELD:
            key=k+"_"+c
            keys.append(key)
            yield job(key,["menu_execute39.py","final",k,c],files(k,c,"final"),pool="gpu",sources=STATIC,
                inputs=[CHECK,READY,REPLY,actions_file(k,c),files(k,c,"receive")[1]])
    yield job("seal",["menu_execute39.py","seal",stage],[STAGES[stage]],deps=keys,sources=STATIC)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        stage=sys.argv[2]
        assert read(CHECK)["source"]==source()
        run("motion"+stage,graph(stage),dict(cpu=6,gpu=2),reserve=32000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"teach":teach,"issue":issue,"final":final,"seal":seal}[mode](*sys.argv[2:])
