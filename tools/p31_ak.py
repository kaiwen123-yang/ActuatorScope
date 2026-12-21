"""Replay AK60 offline. Score at equal calibration false alarm budgets and audit sample age."""
from pathlib import Path
import argparse,json
import numpy as np
from p30_ak import w,scan,acquire,masked,peaks,repeat,turns
from p26_score import sha,RES
from p19_bench import store_json

def alarms(y,raw,cal_y,cal_x,threshold,meta):
    # Use calibration negatives from a separate run; cutoff targets 5% calibration FPR.
    neg=cal_x[cal_y<=threshold]
    assert len(neg)>0
    cut=np.quantile(neg,.95,method="higher")
    labels=y>threshold
    out=[]
    for rule,level in (("raw",threshold),("budget",cut),
                       ("upper",threshold-np.quantile(cal_y-cal_x,.9,method="higher"))):
        calls=raw>level
        out.append(dict(**meta,rule=rule,n=len(y),high=int(labels.sum()),tp=int((labels&calls).sum()),
              fp=int((~labels&calls).sum()),cut=float(level),event_level=float(threshold),
              cal_neg=len(neg),cal_fp=int((neg>level).sum()),mae=float(abs(raw-y).mean())))
    return out


def current(pieces):
    results=[]
    for j,kind in enumerate(w.WAVES):
        other=w.WAVES[1-j]
        for cond in ("normal","hidden_tail","half"):
            train=w.subset([pieces[other,r] for r in (1,2)])
            fit=dict(masked(train,cond),y=train["y"])
            level=np.quantile(peaks(fit["y"]),.9,method="higher")
            for name in ("qvi","fir","history"):
                def forecast(item):
                    inp=masked(item,cond)
                    if name=="history":return np.abs(inp["hist"][:,2,-10:]).max(1)
                    return peaks(w.estimate(fit,inp,name)[0])
                for held in (1,2,3):
                    test=pieces[kind,held]
                    pred=forecast(test)
                    if cond=="hidden_tail":
                        bad=test["hist"].copy();bad[:,:,-2:]=np.nan
                        np.testing.assert_array_equal(forecast(dict(test,hist=bad)),pred)
                    for domain,cal in (("source",pieces[other,3]),("target",pieces[kind,held%3+1])):
                        assert cal is not test
                        results+=alarms(peaks(test["y"]),pred,peaks(cal["y"]),forecast(cal),level,
                          dict(signal=kind,condition=cond,held=held,cal=domain,model=name))
    return results


def timeline(folder):
    # Elapsed time since latest delivered response, independently measured in the application clock.
    rows=[]
    for tag,patterns in (("band",("chirp","multisine")),("turn",("turn",))):
        items=w.read(folder/tag/"events.csv")
        for kind in patterns:
            for i in range(1,4):
                q=[int(r["mono_ns"]) for r in items if r["kind"]==kind and r["phase"]=="response"
                        and int(r["repetition"])==i and r["event"]=="status"]
                ts=np.array(q)
                assert np.all(np.diff(ts)>0)
                for period in (17,20,34):
                    rates=[];stale=[];delays=[]
                    for phase in range(20):
                        t=np.arange(ts[0]+phase*1000000,ts[-1],period*1000000)
                        idx=np.searchsorted(ts,t,side="right")-1
                        assert (idx>=0).all() and (ts[idx]<=t).all()
                        rates.append(float((np.diff(idx)==0).mean()))
                        lag=(t-ts[idx])*1.e-6
                        stale.append(float((lag>17.).mean()))
                        delays.extend(lag.tolist())
                    rows.append(dict(signal=kind,run=i,frames=len(ts),period=period,phases=20,
                            repeat=float(np.mean(rates)),repeat_min=min(rates),repeat_max=max(rates),
                            over17=float(np.mean(stale)),p50=float(np.median(delays)),p95=float(np.quantile(delays,.95)),
                            p99=float(np.quantile(delays,.99)),max=float(max(delays))))
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("b",type=Path);cli.add_argument("u",type=Path)
    a=cli.parse_args();folder=a.b/"ak"
    _,_,hashes=scan(folder)
    parent=json.loads((RES/"p29_ak.json").read_text())
    assert hashes==parent["inputs"]
    assert all(sha(folder/k/"events.csv")==v for k,v in parent["derived"].items())
    old=json.loads((RES/"p30_ak.json").read_text())
    assert repeat(folder)==old["legs"] and turns(folder)==old["turns"]
    rows=current(acquire(folder)); timing=timeline(folder)
    assert len(rows)==324 and len(timing)==27
    for r in rows:
        if r["model"]!="history" and r["rule"]!="budget":
            t=next(a for a in old["wave"] if a["test"]==r["signal"] and a["held"]==r["held"]
                and a["model"]==r["model"] and a["condition"]==r["condition"] and a["cal"]==r["cal"]
                and a["rule"]==("raw" if r["rule"]=="raw" else "upper90"))
            # Verify the original thresholding, permitting only exact-boundary roundoff.
            assert t["above"]==r["high"] and t["n"]==r["n"]
            if r["rule"]=="raw":assert (t["tp"],t["fp"])==(r["tp"],r["fp"])
    f=a.u/"export/p31_ak.json"
    assert not f.exists()
    store_json(f,dict(code=sha(Path(__file__)),source=sha(RES/"p30_ak.json"),rows=rows,timing=timing,offline=True))
    print("PASS timeline 9 records, current risk 6 wave records, P22 legs and P23 turns")
