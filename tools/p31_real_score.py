"""Aggregate per-file and per-record evidence. Do not pool units or count windows as devices."""
from pathlib import Path
import argparse,json
import numpy as np
from p26_score import RES,sha,ROOT
from p26_public_score import inputs
from p31_tables import put


def ratio(x,y):
    return x/y if y else ""


def public(source,write=False):
    f=RES/"p31_public.npz";m=json.loads(f.with_suffix(".json").read_text())
    assert sha(f)==m["sha"] and sha(ROOT/"tools/p31_public.py")==m["code"]
    old=RES/"p26_public_data.json"
    assert m["source"]==sha(old)
    assert all(sha(source/k)==v for k,v in json.loads(old.read_text())["sources"].items())
    idx,lookup,groups=inputs(source)
    x=np.load(f,allow_pickle=False)["errors"]
    assert len({tuple(v) for v in m["index"]})==len(m["index"])==839
    assert x.shape==(839,2,7) and np.isfinite(x).all() and np.all(x[:,:,:2]>=0)
    assert np.all(x[:,0,5:]==x[:,1,5:]) and (x[:,:,3]<=x[:,:,5]).all() and (x[:,:,4]<=x[:,:,6]-x[:,:,5]).all()
    tasks=[(idx[j][0],idx[j][1],k) for j,k in m["index"]]
    assert sum(k=="displacement" for _,_,k in tasks)==430
    rows=[];comparisons=[]
    for key in sorted(set(tasks)):
        ds,split,chan=key
        ix=[j for j,k in enumerate(tasks) if k==key]
        v=x[ix]
        unit={"ced":"sensor","emps":"mm"}.get(ds,"mrad") if chan=="displacement" else "source"
        col=dict(dataset=ds,split=split,channel=chan,unit=unit,files=len(ix))
        for j,arm in enumerate(("kinematic","all")):
            a=v[:,j];s=a.sum(0)
            rows.append(dict(**col,model=arm,mae=a[:,0].mean(),rmse=a[:,1].mean(),bias=a[:,2].mean(),
                      cases=int(s[6]),high=int(s[5]),recall=ratio(s[3],s[5]),fpr=ratio(s[4],s[6]-s[5])))
        gap=v[:,1,0]-v[:,0,0]
        comparisons.append(dict(**col,difference=gap.mean(),change_pct=100.*gap.mean()/max(1.e-12,v[:,0,0].mean()),
                   better_files=int((gap< -1.e-10).sum()),worse_files=int((gap>1.e-10).sum())))
    assert sum(r["channel"]=="displacement" for r in comparisons)==24
    put("public_summary",rows,write);put("public_diff",comparisons,write)


def ak(write=False):
    m=json.loads((RES/"p31_ak.json").read_text())
    assert m["offline"] and m["code"]==sha(ROOT/"tools/p31_ak.py") and m["source"]==sha(RES/"p30_ak.json")
    assert len(m["rows"])==324 and len(m["timing"])==27
    rows=[];timing=[]
    for tag in ("chirp","multisine","turn"):
        for t in (17,20,34):
            v=[r for r in m["timing"] if r["period"]==t and r["signal"]==tag]
            assert len(v)==3 and all(r["phases"]==20 for r in v)
            timing.append(dict(signal=tag,period=t,records=len(v),frames=sum(r["frames"] for r in v),
                   **{k:np.mean([r[k] for r in v]) for k in ("repeat","over17","p50","p95","p99")},
                   max_ms=max(r["max"] for r in v)))
    keys=("signal","condition","model","cal","rule")
    for tag in sorted({tuple(v[k] for k in keys) for v in m["rows"]}):
        v=[r for r in m["rows"] if tuple(r[k] for k in keys)==tag]
        assert sorted(r["held"] for r in v)==[1,2,3]
        n,high,tp,fp,neg,bad=[sum(r[k] for r in v) for k in ("n","high","tp","fp","cal_neg","cal_fp")]
        if tag[-1]=="budget":assert bad/neg<=.0500001
        rows.append(dict(**dict(zip(keys,tag)),records=3,n=n,high=high,tp=tp,fp=fp,miss=high-tp,
             recall=ratio(tp,high),fpr=ratio(fp,n-high),cal_fpr=ratio(bad,neg),mae=np.mean([r["mae"] for r in v])))
    put("ak_risk",rows,write);put("ak_time",timing,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--source",type=Path,default=RES)
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args();public(a.source,a.write);ak(a.write)
