"""Diagnostic reference and motion-dependent subtraction for locked current forecasts. No refitting."""
from base39 import *
import free_score39 as original
from free_score39 import data,fit,signal,GAINS,AXES,W
from jobs39 import job,run

BASE=OUT/"paired"/"report"
BASE.mkdir(exist_ok=True,parents=True)
APPEND=("mean","physics","linear","motion50","error12","error50","residual50","past50")
OPTIONS=("matched","minus_response","plus_residual","actual")
FIELDS=("matched","response","residual","actual","truth")
SUPPORT=original.R/"free_records.csv"


def components(d,group,predicted,scale):
    observed,reference=group["ix"],group["jx"]
    p,y=group["P"],group["F"]
    def avg(q,ix):
        return np.einsum("t,ntj->nj",W,q[original.window(ix)])
    w,v=[avg(d["current"],ix)for ix in (observed,reference)]
    x,z=[avg(predicted,ix)for ix in (observed,reference)]
    transform=lambda v:original.back(p,scale*v)
    M=transform(w-v)
    D=transform(x-z)
    E=transform(v-z)
    actual=transform(signal(d,observed,predicted))
    gap=float(abs(actual-(M-D+E)).max())
    assert gap<1.e-11
    return (M,D,E,actual,y),gap


def measure(values):
    M,D,E,A,F=values
    energy=(F**2).sum()
    assert energy>1.e-12
    rms=lambda z:np.sqrt(np.mean((z*z).sum(1)))
    project=lambda x:float((x*F).sum()/energy)
    loss=lambda x:rms(x-F)
    stats={name+"_error_N":loss(u)for name,u in zip(OPTIONS,(M,M-D,M+E,A),strict=True)}
    stats.update({name+"_slope":project(x)for name,x in zip(FIELDS,values,strict=True)})
    assert abs(stats["matched_slope"]-stats["response_slope"]+stats["residual_slope"]-stats["actual_slope"])<2.e-10
    # Signed squared-error contributions, averaged over both possible addition orders.
    f0,f1,f2,f3=[stats[k+"_error_N"]**2 for k in OPTIONS]
    change=.5*((f1-f0)+(f3-f2))
    baseline=.5*((f2-f0)+(f3-f1))
    assert abs(change+baseline-(f3-f0))<1.e-9
    stats.update(response_norm_N=rms(D),reference_norm_N=rms(E),response_MSE_N2=change,
             residual_MSE_N2=baseline,relative_MSE_N2=f3-f0)
    return stats


def run_scores():
    d=data.get()
    meta=read(GAINS)
    index=read(fit.LOCK)
    assert meta["sources"]==original.source() and meta["locked"]==sha(fit.LOCK)
    lookup={(a["axis"],a["method"],a["seed"]):a["gain"]for a in meta["rows"]}
    entries=[]
    discrepancies=[]
    for axis,m,s in data.options():
        pred=original.residual(d,axis,m,s,[4],index)
        for part,tag in enumerate(original.prior.TRIALS):
            g=original.panel(d,axis,part)
            values,err=components(d,g,pred,lookup[axis,m,s])
            discrepancies.append(err)
            for record in np.unique(g["group"]):
                ix=g["group"]==record
                entries.append(dict(panel=tag,axis=axis,method=m,seed=s,record=int(record),positions=int(ix.sum()),
                             **measure([v[ix]for v in values])))
    rows=[]
    before=table(SUPPORT)
    keys=tuple(entries[0])[6:]
    match=[]
    drift=[]
    for item in before:
        m=item["method"]
        if m not in APPEND:
            continue
        chosen=[q for q in entries if q["panel"]==item["panel"] and q["axis"]==item["axis"]and
               q["method"]==m and q["record"]==int(item["record"])]
        assert len(chosen)==int(item["seeds"])
        v={k:np.mean([q[k]for q in chosen])for k in keys}
        match.append(abs(v["actual_error_N"]-float(item["contact_N"])))
        drift.append(abs(v["actual_slope"]-float(item["contact_slope"])))
        rows.append(dict(panel=item["panel"],axis=item["axis"],method=m,
                   record=item["record"],positions=item["rows"],seeds=len(chosen),**v))
    assert len(entries)==972 and len(rows)==432 and max(match)<1.e-10 and max(drift)<1.e-10
    totals=[]
    for p in original.prior.TRIALS:
        for a in (*AXES,"all"):
            for m in APPEND:
                group=[v for v in rows if v["method"]==m and v["panel"]==p and (a=="all"or a==v["axis"])]
                total={k:np.mean([q[k]for q in group])for k in keys}
                totals.append(dict(panel=p,axis=a,method=m,records=len(group),
                          increased_by_D=sum(int(v["response_MSE_N2"]>1.e-10)for v in group),**total))
    assert len(totals)==64
    export(BASE/"subtraction_records.csv",rows)
    export(BASE/"subtraction_summary.csv",totals)
    write(BASE/"subtraction_checks.json",dict(source={**original.source(),**signed(__file__)},
       gains=sha(GAINS),previous=sha(SUPPORT),vector=max(discrepancies),metric=max(match),
       slope=max(drift),estimates=len(entries),records=len(rows)))
    print(len(entries),len(rows),max(discrepancies),max(match),max(drift),flush=True)


def graph():
    yield job("vectors",["paired_decompose39.py","decompose"],
          [BASE/("subtraction_"+k+".csv")for k in ("records","summary")]+[BASE/"subtraction_checks.json"],
          inputs=[GAINS,fit.LOCK,SUPPORT],sources=[Path(m.__file__)for m in (original,fit,data)])


if __name__=="__main__":
    if sys.argv[1]=="decompose":
        run_scores()
    else:
        run("subtraction",graph(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
