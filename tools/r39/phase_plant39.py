"""Closed-loop simulation from the single carried state at tick 168. Truth is outside planning."""
from base39 import *
from jobs39 import job,run
import phase_predict39 as pred
from phase_predict39 import data,d,TRAIN,CAL,TEST,PILOT,ROOT,R
from phase_data39 import bank,CASES,CONDITIONS,FIRST,AFTER

STATIC=[Path(q.__file__)for q in (pred,data,d,bank,bank.sim,bank.laws37,bank.independent,data.u)]
PILOT_FILE=R/"phase_plant_pilot.json"
TRAINED=ROOT/"body/learning.json"
RECEIVED=ROOT/"body/received.json"
FINAL=ROOT/"truth/final.json"
LEARNING=[(k,name,"early")for k in (*TRAIN,*CAL)for name in CASES]
ACTIVE=[(k,name,c)for k in TEST for name in CASES for c in CONDITIONS]
PACKS=dict(learning=TRAINED,prefix=RECEIVED,final=FINAL)


def source():
    return {**pred.source(),**signed(__file__,*STATIC)}


def key(k,name,c):
    return "_".join((k,name,c))


def files(k,name,c,step):
    assert step in ("body","truth")
    a=ROOT/step/(key(k,name,c)+".npz")
    return a,a.with_suffix(".json")


def prior(k,step):
    if k==PILOT:
        return sha(pred.CHECK)
    if k in TEST:
        return sha(FIRST if step=="body"else AFTER)
    return sha(pred.LOCK)


def body(k,name,c,v,h,sub=4):
    first=bank.prepare(d.KINDS[k],h["z"],h["x"],data.pulse(name),v["cmd"][:,-1],h["noise"],sub)
    trace=first["body"]
    np.testing.assert_array_equal(trace[:,:,:,0],np.broadcast_to(trace[:,:1,:,0],trace[:,:,:,0].shape))
    assert (trace[...,-1,0]==0.).all()
    if c in ("none","late"):
        for value in first.values():
            np.testing.assert_array_equal(value[:,:,0],value[:,:,1])
    return first


def issue(k,name,c):
    stamp=prior(k,"body")
    if k in TEST:
        assert read(FIRST)["prediction"]==sha(pred.LOCK) and k in read(FIRST)["groups"]
    obj=body(k,name,c,data.get(k),data.plant(k,name,c))
    a,r=files(k,name,c,"body")
    save(a,**obj)
    equal=(obj["sensor"][:,:,0]==obj["sensor"][:,:,1]).all((2,3))
    write(r,dict(source=source(),initial=sha(d.files(k)[-1]),triple=[k,name,c],
                 actual=sha(a),prior=stamp,same=int(equal.sum())))


def prefix(k,name,c,only=True):
    a,r=files(k,name,c,"body")
    v=read(r)
    assert v["source"]==source()and v["prior"]==prior(k,"body")and v["actual"]==sha(a)
    assert v["triple"]==[k,name,c]
    return load(a,"sensor")["sensor"] if only else load(a)


def trial(k,name,c,v,h,head,sub=4):
    assert bank.laws37.CONTINUE.integral==bank.laws37.CONTINUE.current==0.
    target=v["options"]
    cost,out=bank.continue_task(d.KINDS[k],target,h["z"],head["end"],head,h["noise"],h["past"],
                               data.candidate(target,name),sub,True)
    result=dict(price=cost,motion=out["signals"],command=out["commands"])
    if name=="local":
        for a in result.values():
            np.testing.assert_array_equal(a[:,:,:,:,0],a[:,:,:,:,1])
    if c=="none":
        for a in result.values():
            np.testing.assert_array_equal(a[:,:,:,0],a[:,:,:,1])
    return result


def suffix(k,name,c):
    stamp=prior(k,"truth")
    if k in TEST:
        assert read(AFTER)["first"]==sha(FIRST)and key(k,name,c)in read(AFTER)["groups"]
    v,h=data.get(k),data.plant(k,name,c)
    first=prefix(k,name,c,False)
    n=len(v["cmd"])
    output={}
    for j in range(0,n,24):
        use=slice(j,min(j+24,n))
        cut=lambda a:{s:value[use]for s,value in a.items()}
        q=trial(k,name,c,cut(v),cut(h),cut(first))
        for s,arr in q.items():
            if s!="price"and k in TRAIN:
                continue
            if s not in output:
                output[s]=np.empty((n,*arr.shape[1:]),arr.dtype)
            output[s][use]=arr
    a,r=files(k,name,c,"truth")
    save(a,**output)
    write(r,dict(source=source(),triple=[k,name,c],prior=stamp,actual=sha(a),prefix=sha(files(k,name,c,"body")[1]),
          count=n*7*2*2*17))
    print(k,name,c,n*7*2*2*17,flush=True)


def charges(k,name,c,small=False):
    a,r=files(k,name,c,"truth")
    v=read(r)
    assert v["source"]==source()and v["prior"]==prior(k,"truth")and v["actual"]==sha(a)
    assert v["triple"]==[k,name,c]and v["prefix"]==sha(files(k,name,c,"body")[1])
    return load(a,"price")["price"] if small else load(a)


def seal(scope):
    registry={}
    count=0
    for k,name,c in (LEARNING if scope=="learning"else ACTIVE):
        for step in ("body","truth"):
            if step=="truth"and(scope=="prefix" or k in CAL):
                continue
            a,r=files(k,name,c,step)
            v=read(r)
            assert v["source"]==source()and v["actual"]==sha(a)and v["prior"]==prior(k,step)
            assert v["triple"]==[k,name,c]
            registry[step+"_"+r.name]=sha(r)
            count+=v.get("count",0)
            if name=="local"and step=="body":
                assert sha(a)==sha(files(k,"lead",c,"body")[0])
            if c=="none"and name=="delay":
                assert sha(a)==sha(files(k,"lead",c,step)[0])
            if c=="late"and step=="body":
                assert sha(a)==sha(files(k,name,"none","body")[0])
    assert count==dict(learning=4096*4*476,prefix=0,final=4096*16*476)[scope]
    write(PACKS[scope],dict(source=source(),scope=scope,items=registry,count=count))
    print(scope,len(registry),count,flush=True)


def pilot():
    details=[]
    for name in CASES:
        for c in CONDITIONS:
            n=6
            part=lambda a:{k:z[:n]for k,z in a.items()}
            v=part(data.get(PILOT))
            h=part(data.plant(PILOT,name,c))
            a=body(PILOT,name,c,v,h)
            x=trial(PILOT,name,c,v,h,a)
            b=body(PILOT,name,c,v,h,8)
            y=trial(PILOT,name,c,v,h,b,8)
            details.append(dict(name=name,case=c,parents=n,candidates=n*476,
                    max_peak_difference=float(abs(x["price"][...,11]-y["price"][...,11]).max()),
                    command_change=float((x["command"]!=y["command"]).mean())))
        issue(PILOT,name,"early")
        suffix(PILOT,name,"early")
    assert sha(files(PILOT,"lead","early","body")[0])==sha(files(PILOT,"local","early","body")[0])
    write(PILOT_FILE,dict(source=source(),records=details,
          actual={m:sha(files(PILOT,m,"early","truth")[1])for m in CASES}))


def graph(scope):
    before=dict(learning=pred.LOCK,prefix=FIRST,final=AFTER)[scope]
    names=[]
    for k,name,c in (LEARNING if scope=="learning"else ACTIVE):
        t=key(k,name,c)
        if scope!="final":
            yield job(t,["phase_plant39.py","issue",k,name,c],files(k,name,c,"body"),
                      inputs=[before,PILOT_FILE,data.HEAD,d.LOCK,d.files(k)[-1]],sources=STATIC)
            names.append(t)
        if scope!="prefix"and k not in CAL:
            inputs=[before]if scope=="learning"else[before,RECEIVED,files(k,name,c,"body")[1]]
            deps=[t]if scope=="learning"else []
            yield job("answer_"+t,["phase_plant39.py","suffix",k,name,c],files(k,name,c,"truth"),
                      inputs=inputs,sources=STATIC,deps=deps)
            names.append("answer_"+t)
    yield job("seal",["phase_plant39.py","seal",scope],[PACKS[scope]],deps=names,inputs=[before],sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="pilot":
        pilot()
    elif op=="queue":
        scope=sys.argv[2]
        assert read(PILOT_FILE)["source"]==source()
        run("phase"+scope,graph(scope),dict(cpu=int(os.getenv("AS_PHASE_CPU","9")),gpu=1),check="--check"in sys.argv)
    elif op=="seal":
        seal(sys.argv[2])
    else:
        {"issue":issue,"suffix":suffix}[op](*sys.argv[2:])
