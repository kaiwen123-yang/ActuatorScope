"""Realized elastic contact paths. Decision code receives only the sensor subset of a prefix."""
from base39 import *
from jobs39 import job,run
import elastic_data39 as data
from elastic_data39 import d,plant,ROOT,R,LEARN,TRAIN,CAL,TEST,PILOT

PROBE=R/"elastic_truth_pilot.json"
FIRST=ROOT/"choice/first.json"
SECOND=ROOT/"choice/second.json"
FIT=ROOT/"prefix/fit.json"
LABEL=ROOT/"future/fit.json"
HELD=ROOT/"prefix/held.json"
REAL=ROOT/"future/held.json"
STAGES=dict(observation=FIT,labels=LABEL,prefix=HELD,final=REAL)
CASES=("nominal","shift")
FULL=[(k,c)for k in TEST for c in CASES]
STATIC=[Path(data.__file__),Path(plant.__file__),*plant.STATIC]


def source():
    return {**data.source(),**signed(__file__,*STATIC)}


def stamp(k,step):
    if k in TEST:
        return sha(FIRST if step=="prefix"else SECOND)
    return sha(data.LOCK)


def files(k,c,step):
    assert c in CASES and (c!="shift"or k in (*TEST,PILOT))
    assert step in ("prefix","future")and(k not in (*TRAIN,*CAL)or step=="prefix")
    f=ROOT/step/(k+"_"+c+".npz")
    return f,f.with_suffix(".json")


def issue(k,c):
    mark=stamp(k,"prefix")
    if k in TEST:
        assert k in read(FIRST)["groups"]and read(FIRST)["inputs"]==sha(data.LOCK)
    v,h=data.get(k),data.get(k,True)
    z=plant.parameters(k,h,c=="shift")
    pre=plant.prepare(d.KINDS[k],z,v,h,shift=c=="shift")
    a,r=files(k,c,"prefix")
    save(a,**pre)
    write(r,dict(source=source(),inputs=sha(d.files(k)[-1]),prior=mark,output=sha(a),count=len(z)))


def prefix(k,c="nominal",only=True):
    a,r=files(k,c,"prefix")
    obj=read(r)
    assert obj["source"]==source() and obj["prior"]==stamp(k,"prefix") and obj["output"]==sha(a)
    return load(a,"sensor")["sensor"]if only else load(a)


def future(k,c):
    assert k in (PILOT,*LEARN,*TEST)
    mark=stamp(k,"future")
    if k in TEST:
        assert k+"_"+c in read(SECOND)["groups"]and read(SECOND)["first"]==sha(FIRST)
    v,h=data.get(k),data.get(k,True)
    z=plant.parameters(k,h,c=="shift")
    pre=prefix(k,c,False)
    out={}
    for i in range(0,len(z),10):
        piece=slice(i,min(i+10,len(z)))
        part=lambda obj:{key:a[piece]for key,a in obj.items()if key!="z"}
        q=plant.suffix(d.KINDS[k],z[piece],part(v),part(h),part(pre),shift=c=="shift",store=True)
        for x,arr in q.items():
            if x not in out:
                out[x]=np.empty((len(z),*arr.shape[1:]),arr.dtype)
            out[x][piece]=arr
        if i%100==0:
            print(k,c,i,flush=True)
    a,r=files(k,c,"future")
    save(a,**out)
    write(r,dict(source=source(),inputs=sha(files(k,c,"prefix")[1]),prior=mark,output=sha(a),
            count=len(z)*1190))


def readout(k,c="nominal",only=True):
    a,r=files(k,c,"future")
    obj=read(r)
    assert obj["source"]==source() and obj["prior"]==stamp(k,"future")and obj["output"]==sha(a)
    return load(a,"price")["price"]if only else load(a)


def items(stage):
    if stage=="observation":
        return [(k,"nominal")for k in (*TRAIN,*CAL,*LEARN)]
    if stage=="labels":
        return [(k,"nominal")for k in LEARN]
    return FULL


def step(stage):
    return "prefix"if stage in ("observation","prefix")else"future"


def seal(stage):
    keys={}
    counts=0
    for k,c in items(stage):
        s=step(stage)
        a,r=files(k,c,s)
        q=read(r)
        assert q["source"]==source()and q["prior"]==stamp(k,s)and q["output"]==sha(a)
        assert q["inputs"]==sha(d.files(k)[-1]if s=="prefix"else files(k,c,"prefix")[1])
        keys[r.name]=sha(r)
        counts+=q["count"]
    expected=dict(observation=10240,labels=4096*1190,prefix=8192,final=8192*1190)
    assert counts==expected[stage]
    write(STAGES[stage],dict(source=source(),case=stage,items=keys,count=counts))
    print(stage,counts,flush=True)


def pilot():
    issue(PILOT,"nominal")
    future(PILOT,"nominal")
    a=readout(PILOT,only=False)
    assert a["price"].shape==(64,7,2,5,17,15)
    for k,v in plant.costs(a["price"],"combined").items():
        assert not v[:,0,:,:,0].any()
    assert not a["motion"][:,:,:,4,:,:,3].any()
    write(PROBE,dict(source=source(),actual=sha(files(PILOT,"nominal","future")[1]),n=64*1190))


def graph(stage):
    s=step(stage)
    initial=dict(observation=[data.LOCK,PROBE],labels=[FIT,PROBE],
                prefix=[FIRST,PROBE],final=[SECOND,HELD,PROBE])[stage]
    names=[]
    for k,c in items(stage):
        key=k+"_"+c
        names.append(key)
        yield job(key,["elastic_truth39.py","issue"if s=="prefix"else"future",k,c],files(k,c,s),
          inputs=[*initial,d.files(k)[-1]if s=="prefix"else files(k,c,"prefix")[1]],sources=STATIC)
    yield job("seal",["elastic_truth39.py","seal",stage],[STAGES[stage]],deps=names,sources=STATIC,inputs=initial)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        stage=sys.argv[2]
        assert read(PROBE)["source"]==source()
        run("elastic"+stage,graph(stage),dict(cpu=int(os.getenv("AS_ELASTIC_CPU","8")),gpu=1),
                    check="--check"in sys.argv)
    else:
        {"pilot":pilot,"issue":issue,"future":future,"seal":seal}[mode](*sys.argv[2:])
