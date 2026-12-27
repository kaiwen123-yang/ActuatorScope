"""Parent equal-weight current-state errors, retaining failures at either timing interface."""
from base39 import *
from jobs39 import job,run
from scipy.stats import t as student
import instant_fit39 as f
import instant_data39 as d
from instant_data39 import ALL,MODES,SET,NAMES,VIEWS,ROOT,R

CHECKED=R/"instant_check.json"
METRIC=np.array([1000.,1000.,1.,1.])


def stats(difference,family):
    assert difference.shape==(256,)
    center=difference.mean()
    radius=student.isf(.025/family,255)*difference.std(ddof=1)/16.
    return dict(mean_change=center,lower=center-radius,upper=center+radius,
        improved=int((difference<-1.e-12).sum()),worse=int((difference>1.e-12).sum()),family=family)


def measure():
    lock=read(f.PRED)
    assert lock["source"]==f.signature() and lock["models"]==sha(f.LOCK)
    forecasts={}
    for m,s in SET:
        v=f.read_pred(m,s)
        assert lock["estimates"][f.slug(m,s)]==sha(f.held(m,s)[1])
        forecasts[m,s]=v
    assert len(forecasts)==20
    y,_=d.teacher("dev")
    assert y.shape==(40960,4)
    true=y.reshape(256,8,5,4,4)
    for i in range(1,5):
        np.testing.assert_array_equal(true[:,:,0],true[:,:,i])
    seed_rows=[]
    errors={}
    for m,s in SET:
        delta=(forecasts[m,s]-y)*METRIC
        values=delta.reshape(256,8,5,4,4)
        parent=(np.mean(values**2,axis=(1,3)))**.5
        errors[m,s]=parent
        for i,view in enumerate(VIEWS):
            for j,k in enumerate(NAMES):
                x=values[:,:,i,:,j]
                seed_rows.append(dict(model=m,seed=s,view=view,measure=k,parents=256,
                   mean=parent[:,i,j].mean(),p95=np.quantile(parent[:,i,j],.95),peak=parent[:,i,j].max(),
                   bias=x.mean(),point_rms=np.mean(x*x)**.5,max_error=abs(x).max()))
    group={m:np.mean([a for (code,s),a in errors.items() if code==m],0)for m in ALL}
    rows=[]
    pairs=[]
    clocks=[]
    scores=[]
    for m,p in group.items():
        for i,view in enumerate(VIEWS):
            for parent in range(256):
                scores.append(dict(model=m,view=view,parent=parent,**dict(zip(NAMES,p[parent,i],strict=True))))
            for j,k in enumerate(NAMES):
                y=p[:,i,j]
                rows.append(dict(model=m,view=view,measure=k,parents=256,seeds=3 if m in MODES else 1,
                     mean=y.mean(),median=np.median(y),p05=np.quantile(y,.05),p95=np.quantile(y,.95),worst=y.max()))
                if m!="weak":
                    pairs.append(dict(model="weak",other=m,view=view,measure=k,parents=256,
                                **stats(group["weak"][:,i,j]-y,140)))
        for j,k in enumerate(NAMES):
            clocks.append(dict(model=m,measure=k,parents=256,contrast="clock_minus_rotor",
                               **stats(p[:,1,j]-p[:,0,j],32)))
    assert len(pairs)==140 and len(clocks)==32 and len(scores)==10240
    # Independent regression against earlier held-current score (all methods use the same units).
    earlier=table(d.flow.R/"balance_means.csv")
    base=[]
    for view in VIEWS:
        v=next(a["mean"]for a in rows if a["measure"]=="shaft_Nm"and a["model"]=="hold"and a["view"]==view)
        ref=next(q for q in earlier if q["split"]=="dev" and q["view"]==view and int(q["window_ms"])==24)
        assert len(ref)>5
        truth=float(ref[PREVIOUS])
        np.testing.assert_allclose(v,truth,atol=1.e-6,rtol=0.)
        base.append(dict(view=view,cache=v,prior=truth))
    files={}
    for k,r in (("summary",rows),("tests",pairs),("seeds",seed_rows),("clock",clocks),
                ("parents_a",scores[:5120]),("parents_b",scores[5120:])):
        p=R/f"instant_{k}.csv"
        export(p,r)
        files[k]=sha(p)
    write(CHECKED,dict(source={**f.signature(),**signed(__file__)},predictions=sha(f.PRED),labels=sha(d.HIST),
           parents=256,query_rows=40960,tests=140,timing=32,regression=base,files=files))
    print("current state tests",len(pairs),flush=True)


def graph():
    outputs=[R/f"instant_{k}.csv"for k in ("summary","tests","seeds","clock","parents_a","parents_b")]
    yield job("score",["instant_score39.py","measure"],[*outputs,CHECKED],
        sources=[Path(f.__file__),Path(d.__file__),Path(d.flow.__file__)],
        inputs=[f.PRED,f.LOCK,d.HIST,OUT/"state/instantfit.report.json",d.flow.R/"balance_means.csv"])


PREVIOUS="current_last_now"
if __name__=="__main__":
    if sys.argv[1]=="measure":
        measure()
    else:
        run("instantscore",graph(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
