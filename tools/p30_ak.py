"""Risk diagnostics of recorded AK60 feedback. Peaks are sampled Iq proxies only."""
import argparse,json
from pathlib import Path
import numpy as np
from p29_ak import scan,acquire,w,records,masked
from p26_score import sha,RES
from p19_bench import store_json


def risk(y,pred,cal,observed,threshold,info):
    delta=cal-observed
    p=pred+np.median(delta)
    bound=pred+np.quantile(delta,.9,method="higher")
    actual=y>threshold
    rows=[]
    for name,a in (("raw",pred),("adjust",p),("upper90",bound)):
        hit=a>threshold
        rows.append(dict(**info,rule=name,n=len(y),threshold_A=float(threshold),peak_mae_A=float(abs(a-y).mean()),
           above=int(actual.sum()),tp=int((actual&hit).sum()),fp=int((~actual&hit).sum()),
           missed=int((actual&~hit).sum()),coverage=float((y<=a+1.e-10).mean()),max_short_A=float((y-a).max())))
    return rows


def peaks(y):
    return np.abs(y[:,:,2]).max(1)


def wave(v):
    rows=[];forecast=[]
    for j,target in enumerate(w.WAVES):
        source=w.WAVES[1-j]
        for cond in ("normal","half","hidden_tail"):
            for mode in ("fir","qvi"):
                # Frozen source fit, with source-only or separately observed target calibration.
                train=w.subset([v[source,1],v[source,2]])
                train0=dict(masked(train,cond),y=train["y"])
                threshold=np.quantile(peaks(train["y"]),.90,method="higher")
                def predict(item):
                    return w.estimate(train0,masked(item,cond),mode)[0]
                ref=v[source,3]
                ref_forecast=predict(ref)
                for held in (1,2,3):
                    test=v[target,held]
                    pred=predict(test)
                    e=pred-test["y"]
                    q,vel,iq=np.sqrt((e**2).mean((0,1)))
                    info=dict(test=target,held=held,condition=cond,model=mode)
                    forecast.append(dict(**info,n=len(e),angle_deg=q,erpm=vel,iq_A=iq,
                                      peak_mae_A=abs(peaks(pred)-peaks(test["y"])).mean()))
                    for method in ("source","target"):
                        cal=ref if method=="source" else v[target,held%3+1]
                        fc=ref_forecast if method=="source" else predict(cal)
                        assert cal is not test
                        rows.extend(risk(peaks(test["y"]),peaks(pred),peaks(cal["y"]),peaks(fc),
                                         threshold,dict(**info,cal=method)))
    return rows,forecast


def repeat(folder):
    raw=list(records((folder/"P22/raw.log").read_bytes().splitlines(),"can1",104))
    logs=[v for v in raw if v["kind"]=="status"]
    ts=np.array([r["stamp_ns"] for r in logs])
    iq=np.array([r["iq_feedback"] for r in logs])
    legs=w.read(folder/"P22/legs.csv")
    peaks=[];groups=[];runs=[]
    for row in legs:
        t=int(row["first_tx_ns"]);idx=np.searchsorted(ts,t);end=np.searchsorted(ts,t+200000000,side="right")
        assert end==idx+10
        peaks.append(abs(iq[idx:end]).max())
        groups.append((row["group"],row["direction"],float(row["nominal_span_deg"]),int(row["setting_erpm"])))
        runs.append(int(row["run"]))
    v=np.array(peaks);run=np.array(runs)
    out=[]
    for i in (1,2,3):
        fit=i%3+1;cal=6-i-fit
        def template(test):
            return np.array([v[np.array([g==groups[j] for g in groups])&(run==fit)].mean() for j in np.flatnonzero(run==test)])
        ref=np.quantile(v[run==fit],.9,method="higher")
        out.extend(risk(v[run==i],template(i),v[run==cal],template(cal),ref,dict(held=i,fit=fit,cal=cal)))
    return out


def turns(folder):
    raw=w.read(folder/"turn/events.csv");y=[];pred=[]
    for j in (1,2,3):
        rows=[r for r in raw if r["event"]=="status" and r["phase"]=="response" and int(r["repetition"])==j]
        v=np.abs(np.array([float(r["iq_A"]) for r in rows]));cuts=np.arange(12,len(v)-9,10)
        y.append(v[cuts[:,None]+np.arange(10)].max(1))
        pred.append(v[cuts[:,None]-np.arange(1,11)].max(1))
    result=[]
    for i in range(3):
        j=(i+1)%3;k=(i+2)%3
        result.extend(risk(y[i],pred[i],y[k],pred[k],np.quantile(y[j],.90,method="higher"),
                           dict(held=i+1,fit=j+1,cal=k+1)))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("b",type=Path);p.add_argument("t",type=Path);a=p.parse_args()
    folder=a.b/"ak"
    _,_,hashes=scan(folder)
    old=json.loads((RES/"p29_ak.json").read_text())
    assert hashes==old["inputs"] and all(sha(folder/k/"events.csv")==v for k,v in old["derived"].items())
    rows,fc=wave(acquire(folder))
    out=a.t/"export/p30_ak.json"
    assert not out.exists()
    store_json(out,dict(code=sha(Path(__file__)),source=sha(RES/"p29_ak.json"),offline=True,
               wave=rows,forecast=fc,legs=repeat(folder),turns=turns(folder)))
    print("PASS 6 recorded waveforms, 108 legs, 3 turns; one unloaded device")
