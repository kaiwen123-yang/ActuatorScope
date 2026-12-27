"""Exact AB14 policy and plant replay. No new library, hypotheses, signs or load labels at decision time."""
from base39 import *
from jobs39 import job,run
import phase_policy39 as old
import phase_score39 as score
import elastic_data39 as data
from elastic_data39 import DEV,EXAM,d,u
from phase_policy39 import pred,sim,train,CONDITIONS
from phase_predict39 import tensor,model,anchor,t

ROOT=OUT/"risk"
for sub in ("preview","cost","model","prefix","answer","report","decision","train"):
    (ROOT/sub).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
TRAIN=old.TEST
PILOT=TRAIN[0]
CHECK=R/"risk_policy_pilot.json"
FORECAST=ROOT/"preview/locked.json"
FIRST=ROOT/"decision/first.json"
FINAL=ROOT/"decision/second.json"
NEXT=ROOT/"prefix/received.json"
CALIBRATION=ROOT/"cost/dev.json"
TRUTH=ROOT/"cost/exam.json"
STATIC=[Path(a.__file__)for a in (old,score,data,pred,sim,train,model,anchor,d)]
NAME="lead"
B="arrival"


def source():
    return {**score.source(),**data.source(),**signed(__file__,*STATIC)}


def files(k,stage,c=None):
    name=k if c is None else k+"_"+c
    f=ROOT/stage/(name+".npz")
    return f,f.with_suffix(".json")


@t.inference_mode()
def begin(k):
    model.setup()
    v=data.get(k)
    cal=data.calibration(k)
    ids=u.assign(k)[::2]
    res={}
    for s in SEEDS:
        who=np.flatnonzero(ids==s)
        actor=model.fetch(B,s)
        joint=anchor.base.fetch("joint",s)
        for i in range(0,len(who),48):
            ix=who[i:i+48]
            cut=lambda a:{z:q[ix]for z,q in a.items()}
            x=model.context(joint,cut(cal),cut(v))
            q=pred.compute(actor,x,v["options"][ix],NAME)
            for z,arr in q.items():
                a=arr.cpu().numpy()
                if z not in res:
                    res[z]=np.empty((len(ids),*a.shape[1:]),a.dtype)
                res[z][ix]=a
    train.setup()
    val=train.value(v,res,B,NAME)
    values=old.apply(old.models("value",NAME,B),val,"value")
    plan=old.plan(values,NAME,old.calibrated(NAME,B))
    return res,plan


def predict(k):
    assert k in (*DEV,*EXAM)
    q,a=begin(k)
    f,r=files(k,"preview")
    save(f,**q,**{"plan_"+key:v for key,v in a.items()})
    write(r,dict(source=source(),tag=k,inputs=sha(d.files(k)[0]),prior=sha(old.PRIOR),actions=sha(f)))


def preview(k):
    if k in TRAIN:
        return pred.get(k,NAME,B),old.before(k,NAME)[B]
    f,r=files(k,"preview")
    assert read(FORECAST)["items"][r.name]==sha(r)
    assert read(r)["actions"]==sha(f) and read(r)["source"]==source()
    a=load(f)
    return {z:v for z,v in a.items()if not z.startswith("plan_")},{z[5:]:v for z,v in a.items()if z.startswith("plan_")}


def plant(k,c):
    h=data.get(k,True)
    return dict(h,z=h["z"][CONDITIONS.index(c)])


def respond(k,c,q,plan):
    train.setup()
    v=data.get(k)
    real=sim.body(k,NAME,c,v,plant(k,c))
    packet=real["sensor"]
    scores=old.estimates(v,q,packet,old.models("signal",NAME,B),NAME)
    moves=old.response(scores,old.calibrated(NAME,B),plan)
    equal=(packet[:,:,0]==packet[:,:,1]).all((2,3))
    j=moves["selected"].transpose(0,1,3,2)
    np.testing.assert_array_equal(j[:,:,0][equal],j[:,:,1][equal])
    if c in ("late","none"):
        assert equal.all()
    return real,moves


def prefix(k):
    assert k in (*DEV,*EXAM)
    if k in EXAM:
        assert k in read(FIRST)["groups"] and read(FIRST)["forecast"]==sha(FORECAST)
    stamp=sha(FIRST) if k in EXAM else sha(FORECAST)
    q,plan=preview(k)
    for c in CONDITIONS:
        x,reply=respond(k,c,q,plan)
        f,r=files(k,"prefix",c)
        save(f,**x,**reply)
        write(r,dict(source=source(),tag=k,case=c,prior=stamp,result=sha(f)))
    assert sha(files(k,"prefix","late")[0])==sha(files(k,"prefix","none")[0])


def response(k,c,only=True):
    if k in TRAIN:
        assert only
        return old.after(k,NAME,c)[B]
    f,r=files(k,"prefix",c)
    mark=sha(FIRST)if k in EXAM else sha(FORECAST)
    assert read(r)==dict(source=source(),tag=k,case=c,prior=mark,result=sha(f))
    if only:
        return load(f,"mass","selected","score")
    return load(f,"sensor","body","end")


def execute(k,c):
    assert k in (*DEV,*EXAM)
    if k in EXAM:
        assert read(FINAL)["first"]==sha(FIRST) and k+"_"+c in read(FINAL)["groups"]
    stamp=sha(FINAL)if k in EXAM else sha(FORECAST)
    prefix0=response(k,c,False)
    v=data.get(k)
    h=plant(k,c)
    parts=[]
    for j in range(0,len(v["cmd"]),24):
        cut=lambda a:{r:x[j:j+24]for r,x in a.items()}
        out=sim.trial(k,NAME,c,cut(v),cut(h),cut(prefix0))
        parts.append(out["price"])
    price=np.concatenate(parts)
    assert price.shape==(512,7,2,2,17,13)
    f,r=files(k,"cost",c)
    save(f,price=price)
    write(r,dict(source=source(),tag=k,case=c,prior=stamp,inputs=sha(files(k,"prefix",c)[1]),cost=sha(f)))


def outcomes(k,c):
    if k in TRAIN:
        return sim.charges(k,NAME,c,True)
    f,r=files(k,"cost",c)
    lock=TRUTH if k in EXAM else CALIBRATION
    assert read(lock)["items"][r.name]==sha(r)and read(r)["cost"]==sha(f)
    return load(f,"price")["price"]


def pilot():
    k=PILOT
    q,a=begin(k)
    q0,a0=preview(k)
    for d0,d1 in ((q,q0),(a,a0)):
        assert set(d0)==set(d1)
        for key,v in d0.items():
            np.testing.assert_array_equal(v,d1[key])
    errors={}
    for c in CONDITIONS:
        x,out=respond(k,c,q,a)
        f=response(k,c)
        for key,y in out.items():
            np.testing.assert_array_equal(y,f[key])
        cut=lambda obj:{z:p[:3]for z,p in obj.items()}
        trial=sim.trial(k,NAME,c,cut(data.get(k)),cut(plant(k,c)),cut(x))["price"]
        err=float(abs(trial-outcomes(k,c)[:3]).max())
        assert err<1.e-9
        errors[c]=err
    write(CHECK,dict(source=source(),policy=sha(old.FIRST),responses=sha(old.AFTER),conditions=errors,
           parents=512,old=sha(score.FINAL)))
    print(errors,flush=True)


STAGES=dict(preview=FORECAST,calibration=CALIBRATION,receipts=NEXT,execution=TRUTH)


def seal(stage):
    items={}
    if stage=="preview":
        for k in (*DEV,*EXAM):
            f,r=files(k,"preview")
            assert read(r)==dict(source=source(),tag=k,inputs=sha(d.files(k)[0]),prior=sha(old.PRIOR),actions=sha(f))
            items[r.name]=sha(r)
    else:
        for k in DEV if stage=="calibration"else EXAM:
            prior=sha(FORECAST if k in DEV else FIRST)
            for c in CONDITIONS:
                f,r=files(k,"prefix",c)
                assert read(r)==dict(source=source(),tag=k,case=c,prior=prior,result=sha(f))
                if stage!="receipts":
                    f,r=files(k,"cost",c)
                    assert read(r)==dict(source=source(),tag=k,case=c,prior=sha(FORECAST if k in DEV else FINAL),
                           inputs=sha(files(k,"prefix",c)[1]),cost=sha(f))
                items[r.name]=sha(r)
    write(STAGES[stage],dict(source=source(),stage=stage,items=items))
    print(stage,len(items),flush=True)


def graph(stage):
    order=[]
    if stage=="preview":
        for k in (*DEV,*EXAM):
            order.append(k)
            yield job(k,["risk_data39.py","predict",k],files(k,"preview"),pool="gpu",
               sources=STATIC,inputs=[CHECK,old.PRIOR,train.LOCK,data.LOCK,d.files(k)[-1]])
    else:
        for k in DEV if stage=="calibration"else EXAM:
            if stage!="execution":
                order.append(k)
                yield job(k,["risk_data39.py","prefix",k],[f for c in CONDITIONS for f in files(k,"prefix",c)],
                       sources=STATIC,pool="gpu",inputs=[FORECAST,CHECK,*([FIRST]if k in EXAM else [])])
            if stage!="receipts":
                for c in CONDITIONS:
                    label=k+"_"+c
                    order.append(label)
                    yield job(label,["risk_data39.py","execute",k,c],files(k,"cost",c),sources=STATIC,
                      deps=[k]if k in DEV else [],inputs=[FORECAST,*([FINAL,NEXT]if k in EXAM else [])])
    yield job("seal",["risk_data39.py","seal",stage],[STAGES[stage]],deps=order,sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        stage=sys.argv[2]
        assert read(CHECK)["source"]==source()
        run("risk"+stage,graph(stage),dict(cpu=int(os.getenv("AS_RISK_CPU","8")),gpu=3),reserve=26000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"predict":predict,"prefix":prefix,"execute":execute,"seal":seal}[op](*sys.argv[2:])
