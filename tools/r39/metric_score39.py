"""After lock, compare disjoint-axis vector estimates at the exact R12 cuts. No final holdout."""
from base39 import *
from jobs39 import job,run
from collections import defaultdict
import metric_force39 as train
from metric_force39 import old,prior,geom,ROOT,R,NAMES,MAIN,AXES,TRIALS,LOCK

HIST=old.R/"free_records.csv"
FINAL=R/"metric_force_result.json"
CHECK=R/"metric_score_pilot.json"
STATIC=[Path(train.__file__),*train.STATIC]
METRICS=(*old.LABELS,"joint_Nm","weight_min","weight_max","inconsistent_Nm","sigma_m")
OUTS=("seeds","records","means","pairs")


def source():
    return {**train.source(),**dict(evaluation=signed(__file__,*STATIC),same_rows=sha(HIST))}


def arrays(d,axis,panel):
    g=old.panel(d,axis,panel)
    full=(d["axis"]==AXES.index(axis))&(d["part"]==panel)&(d["row"]>=11)
    rows=np.flatnonzero(full&(d["ref"]==0))
    refs=np.flatnonzero(full&(d["ref"]==1))
    mask=d["row"][rows]>=55
    np.testing.assert_array_equal(rows[mask],g["ix"])
    np.testing.assert_array_equal(refs[mask],g["jx"])
    q=old.target(panel)["x"][g["partner"],-1,8:12]
    g["J0"]=geom.source.jacobian(q)
    return g,mask


def predict(archive,which,role,g,mask):
    tag=which+"_"+role
    force,tau,weight=[archive[tag+end][mask].astype("d")for end in ("","_tau","_weight")]
    J=g["J"if role=="contact"else"J0"]
    assert (weight>0).all()and np.abs(np.log(weight).mean(1)).max()<1.e-6
    W=J*weight[:,None]
    x=np.linalg.solve(W@J.transpose(0,2,1)+.035**2*np.eye(3),W@tau[...,None])[:,:,0]
    gap=float(abs(x-force).max())
    assert gap<5.e-4,gap
    return archive[tag][mask],tau,weight,gap


def record_values(g,pred,free,tau,weight):
    expected=np.einsum("bci,bc->bi",g["J"],g["F"])
    seen=np.einsum("bci,bc->bi",g["J"],pred)
    sigma=np.linalg.svd(g["J"],compute_uv=False)[:,-1]
    for rec in np.unique(g["group"]):
        sub=g["group"]==rec
        values=old.metrics(g["F"][sub],pred[sub],free[sub])
        stats=dict(**values,joint_Nm=np.sqrt(np.mean((tau[sub]-expected[sub])**2)),
             weight_min=weight[sub].min(1).mean(),weight_max=weight[sub].max(1).mean(),
             inconsistent_Nm=np.sqrt(np.mean((tau[sub]-seen[sub])**2)),sigma_m=sigma[sub].mean())
        assert list(stats)==list(METRICS)
        yield int(rec),int(sub.sum()),stats


def historical():
    return {(r["panel"],r["axis"],int(r["record"])):r for r in table(HIST)if r["method"]=="R6_quiet"}


def pilot():
    old_values=historical()
    assert len(old_values)==54
    d=old.data.get()
    delta=[]
    for a in AXES:
        for i,part in enumerate(TRIALS):
            g,mask=arrays(d,a,i)
            check=defaultdict(list)
            for s in SEEDS:
                f,r,_=prior.names(a,"p40",s)
                assert sha(f)==read(r)["output"]
                z=load(f)
                x=z[part+"_contact"][mask]
                y=z[part+"_reference"][mask]
                for rec,count,stats in record_values(g,x,y,np.zeros((len(x),4)),np.ones((len(x),4))):
                    assert count==int(old_values[part,a,rec]["rows"])
                    check[rec].append(stats)
            for idx,rows in check.items():
                reference=old_values[part,a,idx]
                for key in old.LABELS:
                    delta.append(abs(np.mean([r[key]for r in rows])-float(reference[key])))
    assert len(delta)==324 and max(delta)<1.e-9
    write(CHECK,dict(source=source(),regression=len(delta),error=max(delta)))
    print(len(delta),max(delta),flush=True)


def evaluation():
    lock=read(LOCK)
    assert lock["source"]==train.source()
    d=old.data.get()
    old_values=historical()
    rows=[]
    records=[]
    pair=[]
    means=[]
    gaps=[]
    for a in AXES:
        for i,part in enumerate(TRIALS):
            g,mask=arrays(d,a,i)
            for m in NAMES:
                aggregate=defaultdict(list)
                for s in SEEDS:
                    f,_,_,r=train.files(a,m,s)
                    assert lock["items"][f.stem]==sha(r) and sha(f)==read(r)["output"]
                    archive=load(f)
                    x,tau,weight,ge=predict(archive,part,"contact",g,mask)
                    y,_,_,gf=predict(archive,part,"reference",g,mask)
                    gaps.extend([ge,gf])
                    for rec,count,stats in record_values(g,x,y,tau,weight):
                        z=dict(panel=part,axis=a,method=m,record=rec,rows=count,seed=s,**stats)
                        rows.append(z)
                        aggregate[rec].append(z)
                for rec,abc in aggregate.items():
                    assert len(abc)==3
                    mean={k:float(np.mean([v[k]for v in abc]))for k in METRICS}
                    records.append(dict(panel=part,axis=a,method=m,record=rec,rows=abc[0]["rows"],**mean))
    assert len(rows)==972 and len(records)==324
    diff=[]
    current={}
    for q in records:
        p,a,r,m=[q[k]for k in ("panel","axis","record","method")]
        current[p,a,r,m]=q
        if m=="plain":
            y=old_values[p,a,r]
            assert int(y["rows"])==q["rows"]
            diff.extend(abs(q[k]-float(y[k]))for k in old.LABELS)
    assert len(diff)==324 and max(diff)<1.e-9
    for part in TRIALS:
        for axis in (*AXES,"all"):
            for m in NAMES:
                take=[x for x in records if x["panel"]==part and axis in ("all",x["axis"])and x["method"]==m]
                mean={k:np.mean([v[k]for v in take])for k in METRICS}
                means.append(dict(panel=part,axis=axis,method=m,files=len(take),rows=sum(v["rows"]for v in take),**mean))
                if m==MAIN:
                    for other in NAMES:
                        if other==m:
                            continue
                        rival=[current[part,q["axis"],q["record"],other]for q in take]
                        changes={}
                        for k in METRICS:
                            delta=np.array([u[k]-v[k]for u,v in zip(take,rival,strict=True)])
                            changes[k]=delta.mean()
                            if k=="contact_N":
                                changes.update(wins=int((delta< -1.e-10).sum()),losses=int((delta>1.e-10).sum()),
                                             worst=delta.max(),best=delta.min(),median=np.median(delta))
                        pair.append(dict(panel=part,axis=axis,against=other,files=len(take),**changes))
    tests={}
    for part in TRIALS:
        a={q["axis"]:q for q in pair if q["panel"]==part and q["against"]=="plain"}
        tests[part]={k:bool(a["all"][k]<0)for k in old.LABELS[:4]}
        tests[part]["axes"]=all(a[axis]["contact_N"]<=0 for axis in AXES)
    for name,data in zip(OUTS,(rows,records,means,pair),strict=True):
        export(R/f"metric_force_{name}.csv",data)
    write(FINAL,dict(source=source(),inputs=sha(LOCK),solves=len(gaps),max_rebuilt=max(gaps),
          baseline=len(diff),error=max(diff),tests=tests,consistent=all(all(x.values())for x in tests.values())))
    print(len(rows),len(records),max(gaps),tests,flush=True)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        assert read(CHECK)["source"]==source()
        work=[job("contacts",["metric_score39.py","score"],[FINAL,*[R/f"metric_force_{k}.csv"for k in OUTS]],
                   sources=STATIC,inputs=[CHECK,LOCK,HIST])]
        run("metricscore",work,dict(cpu=1,gpu=1),check="--check"in sys.argv)
    elif op=="pilot":
        pilot()
    else:
        assert op=="score"
        evaluation()
