"""Recompute per-wave and per-horizon AK60 sensor errors from fixed predictions."""
import csv
from collections import defaultdict
import numpy as np
from core38 import D, DOC, sha, read, load
from training_report38 import emit

P = D/"records"
F = P/"transfer"
C = P/"calibration"


def collect():
    complete=read(F/"done.json")
    assert sha(P/"frozen_ak.csv")==complete["report"]
    plan=read(F/"inputs.json")
    fixed={}
    for stage in ("old","new"):
        path=F/(stage+".json")
        assert sha(path)==complete[stage] and read(path)["data"]==sha(F/"inputs.json")
        for name,val in read(path)["files"].items():
            assert sha(F/name)==val and name not in fixed
            fixed[name]=load(F/name)["pred"]
    assert len(fixed)==68
    meta=read(C/"calibrated.json")
    assert sha(F/"done.json")==meta["version"]
    groups=defaultdict(list)
    for name,n in [("frozen_ak",438),("ak_calibrated",420)]:
        with (P/(name+".csv")).open() as source:
            rows=list(csv.DictReader(source))
        assert len(rows)==n
        assert len({(x["wave"],x["method"],x["seed"],x["mode"],x["repeat"]) for x in rows})==n
        emit(name,rows)
        for x in rows:
            assert int(x.get("n",x.get("windows")))=={"chirp":244,"multisine":144}[x["wave"]]
            groups[x["wave"],x["method"],x["mode"]].append(x)
    def rms(a):
        return np.sqrt(np.mean(a**2,axis=0))
    summary,horizons=[],[]
    for (w,m,mode),pieces in sorted(groups.items()):
        path=C/(w+".npz")
        assert meta["files"][w]==sha(path)
        truth=F/(w+"_target.npz")
        assert sha(truth)==plan["outputs"][w]["truth"]
        y=load(truth)["truth"]
        keys=("drive_mrad","speed_rad_s","current_A","last_mrad","peak_error_A") if "n" in pieces[0] else (
            "q_mrad","v_rad_s","current_A","q_end_mrad","current_peak_A")
        val=np.array([[float(r[k]) for k in keys]for r in pieces])
        assert np.isfinite(val).all() and val.shape==(len(pieces),5)
        brief=dict(wave=w,method=m,mode=mode,records=3,windows=len(y),runs=len(pieces)//3)
        columns=["q_mrad","v_rad_s","current_A","q_end_mrad","peak_error_A"]
        summary.append(dict(**brief,**dict(zip(columns,val.mean(0)))))
        if mode not in ("live","base","stale","frozen"):
            continue
        series=[]
        for i,a in enumerate(pieces):
            seed=a["seed"]
            forecast=(fixed[f"lock_{w}_{m}_{seed}.npz"] if mode=="frozen"
                else load(path,f"{m}_{seed}_{mode}")[f"{m}_{seed}_{mode}"])
            j=int(a["repeat"])-1
            sl=slice(j*(len(y)//3),(j+1)*(len(y)//3))
            e=(forecast[sl]-y[sl])*np.array([1000.,1.,1.])
            np.testing.assert_allclose(rms(e.reshape(-1,3)),val[i,:3],rtol=1.e-10)
            np.testing.assert_allclose(rms(e[:,-1])[0],val[i,3],rtol=1.e-10)
            peak=abs(abs(forecast[sl,:,2]).max(1)-abs(y[sl,:,2]).max(1)).mean()
            np.testing.assert_allclose(peak,val[i,4],rtol=1.e-10)
            series.append(rms(e))
        for j,errors in enumerate(np.mean(series,axis=0)):
            horizons.append(dict(**brief,horizon=j+1,nominal_ms=20*(j+1),
                                **dict(zip(columns[:3],errors))))
    emit("ak_summary",summary)
    emit("ak_horizons",horizons)
    print(len(summary),len(horizons),"groups and horizons")


if __name__=="__main__":
    collect()
