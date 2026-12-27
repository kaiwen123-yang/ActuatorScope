"""Training-only opportunity before introducing a switch-aware electromechanical filter."""
from base39 import *
from jobs39 import job,run
import elastic_plant39 as plant
from elastic_plant39 import d,ROOT,R,CACHED,MASS,BASIS,u

TAGS=d.TRAIN[:2]
PILOT=R/"elastic_plant_pilot.json"
REPORT=R/"elastic_screen.csv"
STATIC=[Path(plant.__file__),*plant.STATIC]


def source():
    return {**plant.source(),**signed(__file__,*STATIC)}


def compare(utility,sensor,prior=MASS):
    # Classes 0,1,2 of the exact same realized prefix evidence. Reveal only the equivalence class.
    n=len(sensor)
    assert utility.shape==(n,7,2,5,17)and sensor.shape==(n,7,3,8,3)
    same=(sensor[:,:,:,None]==sensor[:,:,None]).all((-1,-2))
    cls=same.argmax(-1)[:,:,CACHED]
    sort=(cls[...,None]==np.arange(3)).astype(float)
    total=np.einsum("npdwj,w->npdj",utility,prior)
    partial=np.einsum("npdwj,npwb,w->npdbj",utility,sort,prior)
    direct=total.max(-1).mean(2)
    read=partial.max(-1).sum(-1).mean(2)
    full=(utility.max(-1)*prior).sum(-1).mean(2)
    assert (read>=direct-1.e-10).all()and (full>=read-1.e-10).all()
    value=direct.max(-1)
    informed=read.max(-1)
    privileged=full.max(-1)
    choose=np.where(direct>=value[:,None]-1.e-12,read,-np.inf).argmax(1)
    own=read[np.arange(n),choose]
    opportunity=informed-own
    out=dict(direct=value,same_response=own,read=informed,full=privileged,
             update=own-value,switching=opportunity,above=(opportunity>.01).astype(float),
             unrevealed=privileged-informed,pulse=(read.argmax(1)!=0).astype(float))
    np.testing.assert_allclose(out["update"]+out["switching"]+out["unrevealed"],privileged-value,atol=1.e-10)
    return out,read


def test():
    k=d.PILOT
    v,h=d.get(k),d.get(k,True)
    probes=[]
    for kind in u.KINDS:
        for shift in (False,True):
            z=plant.parameters(k,h,shift)
            # Attach nothing: this must still be the original mechanical model, including feedback timing.
            q=z[:,4]
            cmd=np.repeat(plant.PULSE[2:3],len(q),0)
            a=plant.evolve(kind,q,cmd,h["x"],v["cmd"][:,-1],160,4,shift)
            b=u.simulate(kind,q,cmd,h["x"],v["cmd"][:,-1],160,4,True,True)
            for x,y in zip(a,b,strict=True):
                np.testing.assert_array_equal(x,y)
            early=plant.prepare(kind,z,v,h,4,shift)
            for branch in (2,3,4):
                x,y,g,_=plant.evolve(kind,z[:,branch],cmd,h["x"],v["cmd"][:,-1],160,4,shift)
                np.testing.assert_array_equal(x,early["end"][:,2,2])
                np.testing.assert_array_equal(y[...,:6],early["body"][:,2,2,:,1:7])
                np.testing.assert_array_equal(g,early["body"][:,2,2,:,7:])
            cut=lambda x:{k:r[:3]for k,r in x.items()if k!="z"}
            alt=plant.prepare(kind,z[:3],cut(v),cut(h),8,shift)
            x0=plant.suffix(kind,z[:3],cut(v),cut(h),cut(early),"large",4,shift,True)
            y0=plant.suffix(kind,z[:3],cut(v),cut(h),alt,"large",8,shift,True)
            score=plant.costs(x0["price"],"combined")
            same=np.zeros_like(early["sensor"][:3])
            zero,_=compare(score["value"],same)
            assert abs(zero["read"]-zero["direct"]).max()<1.e-10
            assert not x0["motion"][:,:,:,4,...,3].any()
            probes.append(dict(kind=kind,shift=shift,paired=3*1190,
                 max_shaft_Nm=float(abs(x0["price"][...,11]-y0["price"][...,11]).max()),
                 max_joint_mrad=float(abs(x0["price"][...,14]-y0["price"][...,14]).max())))
            print(probes[-1],flush=True)
    write(PILOT,dict(source=source(),probes=probes,empty_reduction=True,common=True))


def paths(k,menu):
    f=ROOT/"screen"/(k+"_"+menu)
    return f.with_suffix(".csv"),f.with_suffix(".json")


def calc(k,choice):
    assert k in TAGS and choice in BASIS
    v,h=d.get(k),d.get(k,True)
    kind=d.KINDS[k]
    z=plant.parameters(k,h)
    prefix=plant.prepare(kind,z,v,h)
    rows=[]
    for j in range(0,len(z),10):
        ix=slice(j,min(j+10,len(z)))
        cut=lambda a:{key:t[ix]for key,t in a.items() if key!="z"}
        price=plant.suffix(kind,z[ix],cut(v),cut(h),cut(prefix),choice)["price"]
        for cost in ("angle","combined"):
            score=plant.costs(price,cost)
            for column in ("value","qualified","gain"):
                for rule,prior in (("mixture",MASS),("early",np.array([.5,.5,0.,0.,0.]))):
                    values,_=compare(score[column],prefix["sensor"][ix],prior)
                    for i in range(len(price)):
                        rows.append(dict(tag=k,parent=j+i,basis=choice,target=cost,metric=column,prior=rule,
                            **{p:q[i]for p,q in values.items()}))
        if not j%100:
            print(k,choice,j,flush=True)
    f,r=paths(k,choice)
    export(f,rows)
    write(r,dict(source=source(),group=k,menu=choice,receipt=sha(d.files(k)[-1]),rows=sha(f),
           parents=len(z),items=len(z)*1190))


def report():
    out=[]
    for menu in BASIS:
        samples=[]
        for k in TAGS:
            f,r=paths(k,menu)
            assert read(r)["rows"]==sha(f)and read(r)["source"]==source()
            samples+=table(f)
        for cost in ("angle","combined"):
            for metric in ("value","qualified","gain"):
                for rule in ("mixture","early"):
                    a=[x for x in samples if x["target"]==cost and x["metric"]==metric and x["prior"]==rule]
                    assert len(a)==len(set((x["tag"],x["parent"])for x in a))==1024
                    out.append(dict(menu=menu,target=cost,metric=metric,prior=rule,parents=len(a),
                               **{k:np.mean([float(x[k])for x in a])for k in list(a[0])[6:]}))
    export(REPORT,out)


def graph():
    keys=[]
    for k in TAGS:
        for m in BASIS:
            tag=k+"_"+m
            yield job(tag,["elastic_screen39.py","calc",k,m],paths(k,m),
                inputs=[d.LOCK,d.files(k)[2],PILOT],sources=STATIC)
            keys.append(tag)
    yield job("report",["elastic_screen39.py","report"],[REPORT],deps=keys,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(PILOT)["source"]==source()
        run("elasticscreen",graph(),dict(cpu=4,gpu=1),check="--check"in sys.argv)
    else:
        {"test":test,"calc":calc,"report":report}[cmd](*sys.argv[2:])
