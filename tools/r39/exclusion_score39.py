"""Free reference comparison across observation cutoffs. Force enters only after the current lock."""
from base39 import *
import exclusion39 as model
import free_score39 as old
import paired_decompose39 as diag
from exclusion39 import R,H,AXES,SEEDS,LOCK,data
from jobs39 import job,run

GAINS=R/"exclude_calibration.json"
REPORT=R/"exclude_results.json"
EARLIER=old.R/"free_records.csv"
SOURCES=[Path(m.__file__)for m in (model,old,data,diag)]


def source():
    return {**model.source(),**old.source(),**signed(__file__,*SOURCES)}


def output(d,index,a,s,h,folds):
    out=np.full_like(d["current"],np.nan)
    for f in folds:
        p,r,_=model.files(a,s,f,h)
        assert index["receipts"][p.stem]==sha(r)and read(r)["pred"]==sha(p)
        trial=load(p)
        rows=trial["rows"]
        np.testing.assert_array_equal(rows,data.split(d,a,f)[1])
        assert np.isnan(out[rows]).all()
        out[rows]=trial["estimate"]
    return out


def fit():
    index=read(LOCK)
    assert index["source"]==model.source()
    d=data.get()
    target=old.target(0)
    scores=[]
    for a in AXES:
        mask=(d["part"]==0)&(d["axis"]!=AXES.index(a))&(d["ref"]==0)&(d["row"]>=55)
        ids=np.flatnonzero(mask)
        location=d["original"][mask]
        assert len(set(d["record"][mask]))==32
        np.testing.assert_array_equal(target["rec"][location],d["record"][ids])
        np.testing.assert_array_equal(target["x"][location,-1,16:20],d["current"][ids])
        tau=np.einsum("nca,nc->na",target["J"][location],target["y"][location,0])
        for s in SEEDS:
            for h in H:
                y=output(d,index,a,s,h,range(4))
                assert np.isnan(y[(d["axis"]==AXES.index(a))|(d["part"]!=0)]).all()
                z=old.signal(d,ids,y)
                g=old.slope(z,tau)
                np.testing.assert_allclose(z*g,data.stated.slope(z,tau,z,True,True),atol=1.e-12)
                scores.append(dict(axis=a,seed=s,withheld=h,gain=float(g),training=digest(ids),records=32,rows=len(ids)))
    assert len(scores)==54
    write(GAINS,dict(cases=scores,source=source(),predictors=sha(LOCK)))
    print("coefficients",len(scores),flush=True)


def evaluate():
    k=read(GAINS)
    assert k["source"]==source()and k["predictors"]==sha(LOCK)
    d=data.get()
    index=read(LOCK)
    tracks=[]
    gaps=[]
    for owner in k["cases"]:
        a,s,h,g=[owner[q]for q in ("axis","seed","withheld","gain")]
        y=output(d,index,a,s,h,[4])
        for part,name in enumerate(old.prior.TRIALS):
            view=old.panel(d,a,part)
            result=old.moments(d,view,y,g)
            signals,error=diag.components(d,view,y,g)
            gaps.append(error)
            if h==50:
                assert abs(signals[1]).max()<1.e-4
            np.testing.assert_allclose(result["y"],signals[3],rtol=0.,atol=1.e-11)
            for record in np.unique(view["group"]):
                f=view["group"]==record
                outcome=old.metrics(view["F"][f],result["y"][f],result["zero"][f])
                terms=diag.measure([v[f]for v in signals])
                tracks.append(dict(panel=name,axis=a,withheld=h,record=int(record),seed=s,n=int(f.sum()),gain=g,
                    **outcome,current_A=float(np.sqrt(np.mean(result["free"][f]**2))),
                    moment_Nm=float(np.sqrt(np.mean((result["tau"][f]-result["estimate"][f])**2))),
                    motion_slope=terms["response_slope"],motion_N=terms["response_norm_N"],
                    motion_N2=terms["response_MSE_N2"],free_N2=terms["residual_MSE_N2"]))
    assert len(tracks)==972
    fields=list(tracks[0])[6:]
    previous={(v["panel"],v["axis"],int(v["record"]),v["method"]):v for v in table(EARLIER)}
    grouped={}
    for a in tracks:
        key=a["panel"],a["axis"],a["withheld"],a["record"]
        grouped.setdefault(key,[]).append(a)
    records=[]
    for key,rows in grouped.items():
        assert len(rows)==3 and len({x["n"]for x in rows})==1
        records.append(dict(panel=key[0],axis=key[1],withheld=key[2],record=key[3],n=rows[0]["n"],
                     **{f:np.mean([v[f]for v in rows])for f in fields}))
    assert len(records)==324
    summary=[]
    contrast=[]
    zero={(q["panel"],q["record"]):q for q in records if q["withheld"]==0}
    assert len(zero)==54
    for part in old.prior.TRIALS:
        for a in (*AXES,"all"):
            for h in H:
                sub=[q for q in records if q["panel"]==part and a in ("all",q["axis"])and q["withheld"]==h]
                summary.append(dict(panel=part,axis=a,withheld=h,files=len(sub),rows=sum(q["n"]for q in sub),
                        **{m:np.mean([q[m]for q in sub])for m in fields}))
                for m in ("H0","error50","R5_free_mean","R6_quiet"):
                    base=[zero[part,q["record"]]if m=="H0"else previous[part,q["axis"],q["record"],m]for q in sub]
                    assert all(int(v["n"if m=="H0"else "rows"])==q["n"]for q,v in zip(sub,base,strict=True))
                    difference={}
                    for label in old.LABELS[:5]:
                        change=np.array([v[label]-float(b[label])for v,b in zip(sub,base,strict=True)])
                        difference[label]=change.mean()
                        if label=="contact_N":
                            difference.update(wins=int((change< -1.e-10).sum()),losses=int((change>1.e-10).sum()),
                                      worst=change.max(),best=change.min(),median=np.median(change))
                    contrast.append(dict(panel=part,axis=a,withheld=h,reference=m,files=len(sub),**difference))
    assert len(summary)==48 and len(contrast)==192
    for code,rows in (("seed",tracks),("records",records),("summary",summary),("pairs",contrast)):
        export(R/("exclude_"+code+".csv"),rows)
    write(REPORT,dict(source=source(),baseline=sha(EARLIER),calibration=sha(GAINS),decomposition=max(gaps),
          estimates=len(tracks),readouts=len(records),tests=len(contrast)))
    print(len(tracks),len(contrast),max(gaps),flush=True)


def graph():
    yield job("fit",["exclusion_score39.py","fit"],[GAINS],inputs=[LOCK],sources=SOURCES)
    yield job("results",["exclusion_score39.py","evaluate"],[REPORT,*[R/f"exclude_{q}.csv"for q in
             ("seed","records","summary","pairs")]],deps=["fit"],inputs=[LOCK,EARLIER],sources=SOURCES)


def test():
    d=data.get()
    examples=table(EARLIER)
    for a in AXES:
        for part,name in enumerate(old.prior.TRIALS):
            view=old.panel(d,a,part)
            for k in np.unique(view["group"]):
                for m in ("error50","R5_free_mean","R6_quiet"):
                    q=[r for r in examples if r["panel"]==name and int(r["record"])==k and
                       r["axis"]==a and r["method"]==m]
                    assert len(q)==1 and int(q[0]["rows"])==(view["group"]==k).sum()
    print("54 paired reference positions and 3 controls",flush=True)


if __name__=="__main__":
    what=sys.argv[1]
    if what=="queue":
        run("excludescore",graph(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
    else:
        {"test":test,"fit":fit,"evaluate":evaluate}[what]()
