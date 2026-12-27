"""Recalibrate only on crossed training-axis predictions. No fitting access to the held axis."""
from base39 import *
from collections import defaultdict
from jobs39 import job,run
import paired_fit39 as new
import paired_decompose39 as separate
import free_score39 as old
from paired_fit39 import AXES,SEEDS,METHODS,ALL,REF,data,ROOT,R,LOCK

GAINS=R/"paired_gains.json"
OUTCOME=R/"paired_review.json"
SOURCES=[Path(v.__file__)for v in (old,new,separate,data)]
FIELDS=(*old.LABELS,"free_current_A","moment_error_Nm","pair_slope","motion_slope","residual_slope",
        "response_MSE_N2","residual_MSE_N2","response_norm_N")
HIST=old.R/"free_records.csv"


def recipe():
    return {**old.source(),**new.source(),**signed(__file__,*SOURCES)}


def predicted(d,axis,m,s,folds,index):
    predictions=np.full_like(d["current"],np.nan)
    for f in folds:
        a,r,_=new.files(axis,m,s,f)
        assert index["members"][data.prefix(axis,m,s,f)]==sha(r)
        assert read(r)["output"]==sha(a)
        source=load(a)
        ix=source["rows"]
        np.testing.assert_array_equal(ix,data.split(d,axis,f)[1])
        assert np.isnan(predictions[ix]).all()
        predictions[ix]=source["estimate"]
    return predictions


def tasks():
    for axis in AXES:
        for m in ALL:
            for s in SEEDS:
                yield axis,m,s


def prepare():
    book=read(LOCK)
    assert book["source"]==new.source()
    held=read(old.GAINS)
    original={(a["axis"],a["seed"]):a["gain"]for a in held["rows"]if a["method"]=="error50"}
    d=data.get()
    outcome=old.target(0)
    slopes=[]
    for axis,m,s in tasks():
        v=predicted(d,axis,m,s,range(4),book)
        keep=(d["ref"]==0)&(d["axis"]!=AXES.index(axis))&(d["part"]==0)&(d["row"]>=55)
        assert np.isnan(v[(d["part"]!=0)|(d["axis"]==AXES.index(axis))]).all()
        ix=np.flatnonzero(keep)
        assert len(set(d["record"][ix]))==32
        j=d["original"][ix]
        np.testing.assert_array_equal(d["record"][ix],outcome["rec"][j])
        np.testing.assert_array_equal(d["current"][ix],outcome["x"][j,-1,16:20])
        tau=np.einsum("nca,nc->na",outcome["J"][j],outcome["y"][j,0])
        r=old.signal(d,ix,v)
        k=old.slope(r,tau)
        np.testing.assert_allclose(data.stated.slope(r,tau,r,True,True),k*r,atol=1.e-12,rtol=1.e-12)
        if m==REF:
            assert k==original[axis,s]
        slopes.append(dict(axis=axis,method=m,seed=s,files=32,count=len(ix),coefficient=k,identity=digest(ix)))
    assert len(slopes)==54
    write(GAINS,dict(inputs=sha(LOCK),signature=recipe(),records=slopes))
    print("calibrated",len(slopes),flush=True)


def totals():
    d=data.get()
    book=read(LOCK)
    gains=read(GAINS)
    assert gains["inputs"]==sha(LOCK)and gains["signature"]==recipe()
    slopes={(r["axis"],r["method"],r["seed"]):r["coefficient"]for r in gains["records"]}
    rows=[]
    gaps=[]
    for axis,m,s in tasks():
        scale=slopes[axis,m,s]
        p=predicted(d,axis,m,s,[4],book)
        for part,label in enumerate(old.prior.TRIALS):
            g=old.panel(d,axis,part)
            q=old.moments(d,g,p,scale)
            c,gap=separate.components(d,g,p,scale)
            gaps.append(gap)
            np.testing.assert_allclose(q["y"],c[3],rtol=0.,atol=1.e-12)
            for record in np.unique(g["group"]):
                mask=g["group"]==record
                result=old.metrics(g["F"][mask],q["y"][mask],q["zero"][mask])
                diag=separate.measure([x[mask]for x in c])
                val=dict(**result,free_current_A=np.sqrt(np.mean(q["free"][mask]**2)),
                        moment_error_Nm=np.sqrt(np.mean((q["tau"][mask]-q["estimate"][mask])**2)),
                        pair_slope=diag["matched_slope"],motion_slope=diag["response_slope"],
                        residual_slope=diag["residual_slope"],response_MSE_N2=diag["response_MSE_N2"],
                        residual_MSE_N2=diag["residual_MSE_N2"],response_norm_N=diag["response_norm_N"])
                assert set(val)==set(FIELDS)
                rows.append(dict(panel=label,axis=axis,method=m,seed=s,record=int(record),
                     rows=int(mask.sum()),gain=scale,**val))
    assert len(rows)==972
    pool=defaultdict(list)
    for item in rows:
        pool[item["panel"],item["axis"],item["record"],item["method"]].append(item)
    records=[]
    for (part,axis,k,m),values in pool.items():
        assert len(values)==3 and len(set(v["rows"]for v in values))==1
        records.append(dict(panel=part,axis=axis,record=k,method=m,rows=values[0]["rows"],
                         **{key:np.mean([v[key]for v in values])for key in FIELDS}))
    assert len(records)==324
    hist={(r["panel"],r["axis"],int(r["record"]),r["method"]):r for r in table(HIST)}
    previous=[]
    for v in records:
        if v["method"]==REF:
            match=hist[v["panel"],v["axis"],v["record"],"error50"]
            for k in (*old.LABELS,"free_current_A"):
                previous.append(abs(float(match[k])-v[k]))
    assert len(previous)==54*7 and max(previous)<1.e-10
    summaries=[]
    paired=[]
    for part in old.prior.TRIALS:
        for axis in (*AXES,"all"):
            for m in ALL:
                take=[v for v in records if v["method"]==m and v["panel"]==part and axis in (v["axis"],"all")]
                summaries.append(dict(panel=part,axis=axis,method=m,files=len(take),
                      rows=sum(q["rows"]for q in take),**{key:np.mean([r[key]for r in take])for key in FIELDS}))
                base={"command":"motion50","pose":"motion50","pair_error":"error50",
                      "self_error":"error50","pair_past":"past50","pair_motion":"motion50"}[m]
                for rival in (base,"R5_free_mean","R6_quiet"):
                    opponent=[hist[part,q["axis"],q["record"],rival]for q in take]
                    assert all(int(v["rows"])==q["rows"]for v,q in zip(opponent,take))
                    changes={}
                    for k in ("contact_N","peak_error_N","free_N","over1","contact_slope"):
                        x=np.array([q[k]-float(o[k])for q,o in zip(take,opponent)])
                        changes["change_"+k]=x.mean()
                        if k=="contact_N":
                            changes.update(wins=int((x< -1.e-10).sum()),losses=int((x>1.e-10).sum()),
                               median=np.median(x),worst=x.max(),best=x.min())
                    paired.append(dict(panel=part,axis=axis,method=m,reference=rival,files=len(take),**changes))
    for key,value in (("seed",rows),("records",records),("summary",summaries),("paired",paired)):
        export(R/f"paired_{key}.csv",value)
    write(OUTCOME,dict(source=recipe(),gains=sha(GAINS),earlier=sha(HIST),gap=max(gaps),
          regression=max(previous),checks=len(previous),attempts=len(rows),files=len(records)))
    print(len(rows),len(records),max(previous),max(gaps),flush=True)


def test():
    assert len(list(tasks()))==54
    x=data.get()
    fixed=read(new.old.LOCK)
    data0=read(old.GAINS)
    table0=table(HIST)
    largest=[]
    for i,a in enumerate(AXES):
        for s in SEEDS:
            chosen=next(g["gain"] for g in data0["rows"]if g["axis"]==a and g["method"]=="error50"and g["seed"]==s)
            ix={data.prefix(a,REF,s,i):sha(new.files(a,REF,s,i)[1])for i in range(5)}
            expected=old.residual(x,a,"error50",s,[4],fixed)
            values=predicted(x,a,REF,s,[4],dict(members=ix))
            np.testing.assert_array_equal(expected,values)
            g=old.panel(x,a,1)
            q=old.moments(x,g,values,chosen)
            c,e=separate.components(x,g,values,chosen)
            largest.append(e)
            np.testing.assert_allclose(q["y"],c[3],atol=1.e-12,rtol=0.)
    print("unchanged held-axis regression",len(largest),max(largest),len(table0),flush=True)


def graph():
    yield job("gain",["paired_score39.py","fit"],[GAINS],sources=SOURCES,inputs=[old.GAINS,LOCK])
    out=[R/f"paired_{s}.csv"for s in ("seed","records","summary","paired")]
    yield job("report",["paired_score39.py","report"],[*out,OUTCOME],deps=["gain"],sources=SOURCES,inputs=[HIST,LOCK])


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        run("pairedscore",graph(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
    else:
        {"test":test,"fit":prepare,"report":totals}[mode]()
