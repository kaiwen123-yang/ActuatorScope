"""B13 held-file scoring, paired phase sensitivity and static controls."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from stop_fit39 import NAMES, CUTS, MASSES, SIZE, shared, run, split, predict


def read(path):
    with np.load(path/"prefix.npz", allow_pickle=False) as f:
        return tuple(f[k] for k in ("keys","x","first","blind"))


def packed(x, keys, blind, mass, cut, ix):
    z = x[ix, :, cut].copy()
    z[...,4] = keys[ix,0,None] if mass==0 else blind[ix,:,mass-1]
    return z.reshape(-1,SIZE)


def job(args):
    path, params = args
    keys, x, _, blind = read(path)
    fn = shared(path/"kernel.so")
    name = params["split"]
    held = params["hold"]
    ix = np.flatnonzero(keys[:, 0 if name=="load" else 2]==held)
    code = NAMES.index(params["method"])
    p = np.asarray(params["params"])
    result = {}
    for mi, mass in enumerate(MASSES):
        cases = [(c,0,.001) for c in range(len(CUTS))]
        if mi < 2:
            cases.extend([(0,1,.001),(0,2,.001),(0,0,.0005),(0,0,.00025)])
        for ci, init, dt in cases:
            z = packed(x, keys, blind, mi, ci, ix)
            result[mass,ci,init,dt] = run(fn,z,code,p,init,dt).reshape(len(ix),20,49)
    return params,ix,result


def fixed(overlay, first):
    eq, rev = [], []
    for row, a in zip(overlay, first.ravel()):
        b, c, _ = predict(tuple(row[:4]),row[4],a)
        eq.append(b)
        rev.append(c)
    eq = np.array(eq).reshape(first.shape)
    rev = np.array(rev).reshape(first.shape)
    last = np.array([v[6+4*(int(v[5])-1)+2] for v in overlay]).reshape(first.shape)
    return first, eq, rev, last


def aggregate(arr):
    return np.median(arr, axis=1)


def summary(err):
    u = aggregate(abs(err))*1000.
    return dict(median_mrad=np.median(u), mean_mrad=u.mean(), p90_mrad=np.percentile(u,90),
                worst_mrad=u.max(), phase_span_mrad=np.median(np.ptp(err,axis=1))*1000,
                files=len(u))


def emit(folder, filename, rows):
    with (folder/filename).open("x", newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate(path, dest, workers):
    keys, x, first, blind = read(path)
    params = [json.loads(a) for a in (path/"stop_parameters.jsonl").read_text().splitlines()]
    assert len(params)==81
    maps = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p, idx, data in pool.map(job, [(path, item)for item in params]):
            for (mass,c,mode,dt),pred in data.items():
                key = (p["split"], mass, p["method"], c, mode, dt)
                if key not in maps:
                    maps[key] = np.full((len(keys), 20, 49), np.nan)
                assert np.isnan(maps[key][idx]).all()
                maps[key][idx] = pred
    assert all(np.isfinite(v).all() for v in maps.values())
    # No score-file or evaluation labels have been opened by the prediction workers.
    with np.load(path/"score_only.npz", allow_pickle=False) as f:
        trace, end = f["trace"], f["end"]
    stat = []
    by = []
    results = {}
    for mi, mass in enumerate(MASSES):
        z = packed(x,keys,blind,mi,0,slice(None))
        prev,eq,rev,now = fixed(z, first)
        baselines = {"same":prev, "equilibrium":eq, "opposite":rev}
        # A local, ordinary regression and an ablation of the first hold.
        tile = lambda col: np.broadcast_to(col[:,None],first.shape)
        features = np.stack((now,eq,tile(keys[:,1]),tile(1/keys[:,2]),
                             z[:,4].reshape(60,20),prev-eq),axis=2)
        for group in ("load","gain"):
            for extra in (False,True):
                pred = np.full((60,20), np.nan)
                for kind,_,train,test in split(keys):
                    if kind!=group:
                        continue
                    a=features if extra else features[:,:,:-1]
                    for h0 in range(20):
                        aa=a[:,h0,:]
                        center,scale=aa[train].mean(0),np.maximum(aa[train].std(0),1.e-8)
                        h=(aa-center)/scale
                        y=end[train]-eq[train,h0]
                        w=np.linalg.solve(h[train].T@h[train]+.1*len(train)*np.eye(h.shape[1]),
                                          h[train].T@(y-y.mean()))
                        pred[test,h0]=eq[test,h0]+y.mean()+h[test]@w
                baselines[group+("_history" if extra else "_ridge")]=pred
        for c in range(len(CUTS)):
            last = fixed(packed(x,keys,blind,mi,c,slice(None)),first)[-1]
            baselines["hold"+str(CUTS[c])]=last
        for method, pred in baselines.items():
            assert np.isfinite(pred).all()
            results[mass,method] = pred
            stat.append(dict(split="reference",mass=mass,method=method,
                             cut_ms=int(method[4:]) if method.startswith("hold") else 0,init="static",
                             step_us=0,**summary(pred-end[:,None]),motion_rmse_mrad="NA",
                             low_mae_mrad="NA",tail_span_mrad="NA",step_change_mrad="NA"))
    for key, pred in maps.items():
        group,mass,method,cut,mode,dt=key
        final=np.median(pred[:,:,41:49],axis=2)
        sl=slice(CUTS[cut]//20,40)
        error=pred[:,:,sl]-trace[:,None,sl]
        low=pred[:,:,sl].min(2)-trace[:,None,sl].min(2)
        travel=np.ptp(pred[:,:,41:49],axis=2)
        twin = maps[group,mass,method,cut,0,.001]
        delta = abs(final-np.median(twin[:,:,41:49],2))
        motion=np.sqrt((error*error).mean(2))*1e3
        stat.append(dict(split=group, mass=mass,method=method, cut_ms=CUTS[cut],
                         init=["path","zero","balance"][mode],step_us=round(dt*1e6),
                         **summary(final-end[:,None]),motion_rmse_mrad=aggregate(motion).mean(),
                         low_mae_mrad=aggregate(abs(low)).mean()*1e3,
                         tail_span_mrad=aggregate(travel).mean()*1e3,
                         step_change_mrad=aggregate(delta).mean()*1e3))
        if cut==0 and mode==0 and dt==.001:
            for i,(m,l,k) in enumerate(keys):
                by.append(dict(split=group,mass=mass,method=method,mass_g=round(1000*m),
                    length_cm=round(100*l),kp=int(k),
                    signed_mrad=np.median(final[i]-end[i])*1000,
                    abs_mrad=np.median(abs(final[i]-end[i]))*1000,
                    eq_mrad=np.median(abs(results[mass,"equilibrium"][i]-end[i]))*1000,
                    reverse_mrad=np.median(abs(results[mass,"opposite"][i]-end[i]))*1000,
                    history_mrad=np.median(abs(results[mass,group+"_history"][i]-end[i]))*1000,
                    motion_mrad=np.median(motion[i]),low_mrad=np.median(abs(low[i]))*1000,
                    spread_mrad=np.ptp(final[i])*1000))
    stat.sort(key=lambda a:(a["split"],a["mass"],a["method"],a["cut_ms"],a["init"],a["step_us"]))
    assert len(by)==60*9*3*2
    dest.mkdir(parents=True, exist_ok=True)
    emit(dest,"stop_scores.csv",stat)
    emit(dest,"stop_by_case.csv",by)
    print(len(stat), len(by), "groups and conditions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    assert __debug__ and 1<=a.workers<=12
    evaluate(a.fit,a.output,a.workers)
