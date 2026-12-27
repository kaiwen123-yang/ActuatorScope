"""Only after the current predictions are locked, calibrate slopes on disjoint records and score."""
from base39 import *
from collections import defaultdict
from functools import lru_cache
import free_data39 as data
import free_fit39 as fit
import omx39 as prior
import quiet39 as reference
from free_data39 import ROOT,AXES,PANELS,LINEAR,NETS,W

R=ROOT/"report"
GAINS=R/"free_gains.json"
LABELS=("contact_N","free_N","over1","peak_error_N","contact_slope","force_rms_N")
DETAIL=(*LABELS,"free_current_A","external_moment_Nm","geometry_N2","moment_N2","interaction_N2",
        "fit_slope","amplitude_gain")


def source():
    return {**fit.source(),**signed(__file__,prior.__file__,reference.__file__)}


@lru_cache(None)
def target(panel):
    return data.old.block("seen",PANELS[panel])


def fetch(d,axis,method,seed,fold,index):
    path,meta,*_=data.paths(axis,method,seed,fold)
    assert sha(meta)==index["subjects"][meta.name]and read(meta)["output"]==sha(path)
    result=load(path)
    ix=result["rows"]
    np.testing.assert_array_equal(data.split(d,axis,fold)[1],ix)
    return ix,result["estimate"]


def residual(d,axis,method,seed,folds,index):
    predicted=np.full_like(d["current"],np.nan)
    for f in folds:
        ix,v=fetch(d,axis,method,seed,f,index)
        assert np.isnan(predicted[ix]).all()
        predicted[ix]=v
    return predicted


def window(ix):
    return ix[:,None]+np.arange(-5,1)


def signal(d,ix,predicted):
    rows=window(ix)
    assert (d["row"][ix]>=55).all()and (d["uid"][rows]==d["uid"][ix,None]).all()
    x=d["current"][rows]-predicted[rows]
    assert np.isfinite(x).all()
    return np.einsum("t,ntj->nj",W,x)


def slope(contact,tau):
    return (contact*tau).sum()/(1.02*(contact**2).sum()+1.e-8)


def calibrate():
    index=read(fit.LOCK)
    assert index["signature"]==fit.source()
    d=data.get()
    stats=[]
    reference_y=target(0)
    for axis,method,seed in data.options():
        keep=(d["part"]==0)&(d["axis"]!=AXES.index(axis))&(d["ref"]==0)&(d["row"]>=55)
        ix=np.flatnonzero(keep)
        assert len(np.unique(d["record"][ix]))==32
        rows=d["original"][ix]
        np.testing.assert_array_equal(d["record"][ix],reference_y["rec"][rows])
        np.testing.assert_array_equal(d["current"][ix],reference_y["x"][rows,-1,16:20])
        assert not reference_y["ref"][rows].any()
        tau=np.einsum("nca,nc->na",reference_y["J"][rows],reference_y["y"][rows,0])
        pred=residual(d,axis,method,seed,range(4),index)
        assert np.isnan(pred[d["axis"]==AXES.index(axis)]).all()
        current=signal(d,ix,pred)
        gain=slope(current,tau)
        np.testing.assert_allclose(gain*current,data.stated.slope(current,tau,current,True,True),atol=1.e-12,rtol=1.e-12)
        stats.append(dict(axis=axis,method=method,seed=seed,files=32,rows=len(ix),gain=float(gain),
             cross_moment=float((current*tau).sum()),energy=float((current*current).sum()),
             positions=digest(ix),sensor_rows=digest(rows)))
    assert len(stats)==54 and len(set((r["axis"],r["method"],r["seed"])for r in stats))==54
    write(GAINS,dict(sources=source(),locked=sha(fit.LOCK),rows=stats))
    print("locked gains",len(stats),flush=True)


def back(P,tau):
    return np.einsum("nca,na->nc",P,tau)


def metrics(F,pred,zero):
    assert F.shape==pred.shape==zero.shape and F.shape[1]==3
    assert np.isfinite(pred).all()and np.isfinite(zero).all()
    norm=lambda z:np.linalg.norm(z)/np.sqrt(len(z))
    width=lambda z:np.linalg.norm(z,axis=1)
    denom=max((F*F).sum(),1.e-16)
    return dict(contact_N=norm(F-pred),free_N=norm(zero),over1=float((width(zero)>1.).mean()),
         peak_error_N=abs(width(F).max()-width(pred).max()),contact_slope=(pred*F).sum()/denom,force_rms_N=norm(F))


def decomposition(F,P,tau,estimate):
    a=back(P,tau)-F
    b=back(P,estimate-tau)
    numbers=np.array([(a*a).sum(),(b*b).sum(),2.*(a*b).sum()])/len(F)
    true=(np.square(back(P,estimate)-F).sum()/len(F))
    gap=abs(true-numbers.sum())
    assert gap<=1.e-10*(1+abs(true))
    return numbers,gap


def panel(d,axis,part):
    raw=target(part)
    mask=(d["axis"]==AXES.index(axis))&(d["part"]==part)&(d["row"]>=55)
    ix,jx=[np.flatnonzero(mask&(d["ref"]==v))for v in (0,1)]
    np.testing.assert_array_equal(d["row"][ix],d["row"][jx])
    rows,free=d["original"][ix],d["original"][jx]
    assert not raw["ref"][rows].any() and raw["ref"][free].all()
    np.testing.assert_array_equal(raw["rec"][rows],d["record"][ix])
    np.testing.assert_allclose(raw["x"][rows,:,:4],raw["x"][free,:,:4],rtol=0.,atol=1.e-12)
    assert np.isfinite(raw["y"][rows,0]).all()
    return dict(ix=ix,jx=jx,F=raw["y"][rows,0],P=raw["P"][rows],P0=raw["P"][free],J=raw["J"][rows],
                group=d["record"][ix],rows=rows,partner=free)


def old_scores(d,axis,part,tag,g):
    # R5 and R6 use more early rows. Select the identical rows before computing any errors.
    full=(d["axis"]==AXES.index(axis))&(d["part"]==part)&(d["row"]>=11)
    contact=np.flatnonzero(full&(d["ref"]==0))
    ref=np.flatnonzero(full&(d["ref"]==1))
    sub=d["row"][contact]>=55
    np.testing.assert_array_equal(contact[sub],g["ix"])
    np.testing.assert_array_equal(ref[sub],g["jx"])
    f,r=prior.files(axis,"matrix",0)
    assert sha(f)==read(r)["pred"] and sha(r)==read(prior.R/"locked.json")[f.stem]
    old=load(f)
    for kind in ("free_mean","history_torque"):
        yield "R5_"+kind,0,old[tag+"_contact_"+kind][sub],old[tag+"_reference_"+kind][sub]
    choice=read(reference.ROOT/"quiet_selection.json")["selected"][axis]
    assert choice=="p40"
    for s in SEEDS:
        p,m,_=reference.names(axis,choice,s)
        assert read(m)["output"]==sha(p)
        x=load(p)
        yield "R6_quiet",s,x[tag+"_contact"][sub],x[tag+"_reference"][sub]


def moments(d,g,predicted,scale):
    ix,jx=g["ix"],g["jx"]
    tau=np.einsum("nca,nc->na",g["J"],g["F"])
    guess=scale*signal(d,ix,predicted)
    base=scale*signal(d,jx,predicted)
    free_residual=predicted[jx]-d["current"][jx]
    return dict(y=back(g["P"],guess),zero=back(g["P0"],base),tau=tau,estimate=guess,
               free=free_residual)


def run():
    meta=read(GAINS)
    assert meta["sources"]==source()and meta["locked"]==sha(fit.LOCK)
    index=read(fit.LOCK)
    d=data.get()
    trials=[]
    gaps=[]
    for axis in AXES:
      for part,tag in enumerate(prior.TRIALS):
        g=panel(d,axis,part)
        groups=g["group"]
        def record(m,s,y,zero,hidden=None,gain=None):
            for k in np.unique(groups):
                flag=groups==k
                out=metrics(g["F"][flag],y[flag],zero[flag])
                extras={key:""for key in DETAIL if key not in LABELS}
                if hidden is not None:
                    h={q:x[flag]for q,x in hidden.items()}
                    decomp,gap=decomposition(g["F"][flag],g["P"][flag],h["tau"],h["estimate"])
                    gaps.append(gap)
                    extras.update(free_current_A=np.mean(h["free"]**2)**.5,
                        external_moment_Nm=np.mean((h["tau"]-h["estimate"])**2)**.5,
                        geometry_N2=decomp[0],moment_N2=decomp[1],interaction_N2=decomp[2],
                        fit_slope=gain,amplitude_gain=np.linalg.norm(y[flag])/np.linalg.norm(g["F"][flag]))
                trials.append(dict(panel=tag,axis=axis,record=int(k),rows=int(flag.sum()),method=m,seed=s,**out,**extras))
        for r in meta["rows"]:
            if r["axis"]!=axis:
                continue
            m,s=r["method"],r["seed"]
            pred=residual(d,axis,m,s,[4],index)
            a=moments(d,g,pred,r["gain"])
            record(m,s,a["y"],a["zero"],a,r["gain"])
        for m,s,y,z in old_scores(d,axis,part,tag,g):
            record(m,s,y,z)
        record("zero",0,np.zeros_like(g["F"]),np.zeros_like(g["F"]))
    export(R/"free_seed.csv",trials)
    records=[]
    grouped=defaultdict(list)
    for v in trials:
        grouped[v["panel"],v["axis"],v["record"],v["method"]].append(v)
    for (tag,axis,k,m),rows in grouped.items():
        assert len(rows)==(3 if m in (*NETS,"R6_quiet")else 1)
        vals={key:(np.mean([z[key]for z in rows])if rows[0][key]!=""else "")for key in DETAIL}
        records.append(dict(panel=tag,axis=axis,record=k,method=m,rows=rows[0]["rows"],seeds=len(rows),**vals))
    assert len(records)==54*12
    export(R/"free_records.csv",records)
    summary=[]
    for tag in prior.TRIALS:
        for axis in (*AXES,"all"):
            panel0=[v for v in records if v["panel"]==tag and axis in ("all",v["axis"])]
            basis={v["record"]:v["contact_N"]for v in panel0 if v["method"]=="R5_free_mean"}
            for m in (*LINEAR,*NETS,"R5_free_mean","R5_history_torque","R6_quiet","zero"):
                rows=[v for v in panel0 if v["method"]==m]
                keys={v["record"]for v in rows}
                assert keys==set(basis) and len(keys)==len(rows)
                diff=np.array([v["contact_N"]-basis[v["record"]]for v in rows])
                summary.append(dict(panel=tag,axis=axis,method=m,files=len(rows),rows=sum(v["rows"]for v in rows),
                   better_than_fixed=int((diff<0).sum()),worst_delta_N=float(diff.max()),difference_N=diff.mean(),
                   **{key:np.mean([v[key]for v in rows])if rows[0][key]!=""else ""for key in DETAIL}))
    export(R/"free_summary.csv",summary)
    write(R/"free_review.json",dict(sources=source(),gains=sha(GAINS),series=sha(data.META),
              trials=len(trials),records=len(records),groups=len(summary),identities=len(gaps),max_gap=max(gaps)))
    print(len(trials),len(records),len(gaps),max(gaps),flush=True)


def test():
    d=data.get()
    count=0
    # Old predictions are only used to check indexing; no new fitted currents or outcomes enter a comparison.
    for axis in AXES:
        for part,tag in enumerate(prior.TRIALS):
            g=panel(d,axis,part)
            for name,s,x,y in old_scores(d,axis,part,tag,g):
                assert x.shape==y.shape==g["F"].shape
            count+=len(x)
    assert count==26537+3274
    rng=np.random.default_rng(391003)
    f=rng.normal(size=(500,3))
    tau=rng.normal(size=(500,4))
    a=rng.normal(size=(500,3,4))
    y=2*tau+rng.normal(size=tau.shape)
    errors,gap=decomposition(f,a,tau,y)
    np.testing.assert_allclose(data.stated.slope(y,tau,y,True,True),y*slope(y,tau))
    assert abs(errors[2])>1.e-4
    print("common",count,"identity",gap,flush=True)


if __name__=="__main__":
    {"test":test,"fit":calibrate,"score":run}[sys.argv[1]]()
