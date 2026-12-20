"""Offline only. Use P22D and P22T decoded exports. Publish summaries, never traces."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np


def read(file):
    with file.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def examples(folder, run):
    events = read(folder/"events.csv")
    tx = [r for r in events if r["phase"] == "target_request"]
    trials = [r for r in tx if r["group"] == "out"]
    assert len(trials) == len({r["trial"] for r in trials}) == 12
    specs = [(r, "short", (float(r["last_speed_setting_erpm"]),)) for r in trials]
    if run:
        for r in read(folder/"legs.csv"):
            start, = [e for e in tx if e["kernel_ns"] == r["first_tx_ns"] and e["trial"] == r["trial"]]
            # Planned command level/span/direction, not a future waypoint or achieved span.
            assert start["last_speed_setting_erpm"] == r["setting_erpm"]
            key = (float(r["setting_erpm"]), float(r["nominal_span_deg"]), r["direction"])
            specs.append((start, r["group"], key))
    for start, name, key in specs:
        t = int(start["mono_ns"])
        trial = [r for r in events if r["trial"] == start["trial"] and r["direction"] == "R"]
        q0 = float([r for r in trial if int(r["mono_ns"]) < t][-1]["position_feedback_deg"])
        if name == "short":
            assert q0 == 5. and float(start["last_target_deg"]) == 6.
            assert start["last_acceleration_field"] == "28"
        samples = [r for r in trial if 0 < int(r["mono_ns"])-t <= 400000000]
        assert all(r["phase"] == "response" for r in samples)
        times = np.array([(int(r["mono_ns"])-t)/1e6 for r in samples])
        assert len(times) == 20 and np.sum(times<=200) == 10 and np.all(np.diff(times)>0)
        vals = np.array([[float(r[k]) for k in ("position_feedback_deg","speed_erpm","iq_A")]
                         for r in samples])
        vals[:,0] -= q0
        # Sensitivity: targets sent by the cutoff, sampled at 20 ms intervals.
        issued = [e for e in tx if e["trial"]==start["trial"] and 0<=int(e["mono_ns"])-t<=200000000]
        cmds = np.array([float([e for e in issued if int(e["mono_ns"])-t<=u][-1]["last_target_deg"])
                         for u in range(20000000,200000001,20000000)])
        yield dict(run=run, name=name, key=key,
                   history=np.column_stack([vals[:10],cmds-q0,np.full(10,q0)]), future=vals[10:])


def pooled_rms(y):
    return np.sqrt(np.mean(y*y,axis=(0,1)))


def ridge(x, y, query):
    # Fixed scale in feedback bins. Objective mean squared loss + ||beta||^2.
    beta = np.linalg.solve(x.T@x + len(x)*np.eye(x.shape[1]), x.T@y.reshape(len(x),-1))
    return (query@beta).reshape(-1,10,3)


def predict(keys, history, train_y, train, test, cols, condition=True):
    # Test labels cannot enter this function.
    groups = sorted(set(keys)) if condition else [None]
    mat = np.array([[float(k==g or g is None) for g in groups] for k in keys])
    denom = mat[train].sum(0)
    assert (denom>0).all() and len(train_y)==sum(train) and not np.any(train & test)
    means = (mat[train].T@train_y.reshape(len(train_y),-1))/denom[:,None]
    ref = (mat@means).reshape(-1,10,3)
    if not cols:
        return ref[test]
    x = (history/np.array([.1,10.,.01,.1,.1]))[:,:,list(cols)].reshape(len(history),-1)
    x = x - mat@((mat[train].T@x[train])/denom[:,None])
    return ref[test] + ridge(x[train],train_y-ref[train],x[test])


def compare(rows, group):
    rows = [r for r in rows if r["name"] == group]
    run = np.array([r["run"] for r in rows])
    keys = [r["key"] for r in rows]
    h, y = (np.stack([r[k] for r in rows]) for k in ("history","future"))
    assert (run>0).sum() == dict(short=36,paired=72,amplitude=36)[group]
    modes = dict(template=(), q=(0,), qv=(0,1), qi=(0,2), qvi=(0,1,2), v=(1,))
    if group == "short":
        modes.update(unaware_q=(0,), unaware_qv=(0,1), unaware_v=(1,), unaware=())
    else:
        modes.update(qu=(0,3,4), quv=(0,3,4,1), qui=(0,3,4,2), quvi=(0,3,4,1,2))
    for split in ("loro","pilot_to_all") if group=="short" else ("loro",):
        folds = (1,2,3) if split=="loro" else (0,)
        errors = {}
        for fold in folds:
            train = ((run!=fold)&(run>0)) if fold else (run==0)
            test = (run==fold) if fold else (run>0)
            assert not (train & test).any()
            err = {"at_issue":predict(keys,h,h[train,:,:3],train,test,())-h[test,:,:3]}
            for method, cols in modes.items():
                pred = predict(keys,h,y[train],train,test,cols,not method.startswith("unaware"))
                err[method] = pred-y[test]
            for method,e in err.items():
                errors.setdefault(method, []).append(e)
                if fold:
                    yield summary(group,split,method,str(fold),e)
        for method,e in errors.items():
            yield summary(group,split,method,"all",np.concatenate(e))


def summary(group, split, method, fold, e):
    a,b,c = pooled_rms(e)
    return dict(group=group,split=split,test_run=fold,model=method,n=len(e),
                target="first10" if method=="at_issue" else "next10",
                q_deg=a, q_mrad=np.deg2rad(a)*1000, v_erpm=b, iq_A=c)


def contrasts(rows):
    # Compare between-setting differences of means with within-setting repeat differences.
    # This estimates reproducibility of a protocol contrast, not matched hidden-state effects.
    for run in (1,2,3,"all"):
        x = [r for r in rows if r["name"]=="short" and (r["run"]==run or (run=="all" and r["run"]))]
        for window in ("history","future"):
            bins = {k:np.stack([r[window][:,:3] for r in x if r["key"]==(k,)]) for k in (40,50,70)}
            for lo,hi in ((40,40),(50,50),(70,70),(40,50),(50,70),(40,70)):
                a,b = bins[lo],bins[hi]
                if lo==hi:
                    i,j = np.triu_indices(len(a),1)
                    delta = b[j]-a[i]
                else:
                    delta = (b.mean(0)-a.mean(0))[None]
                q,v,iq = pooled_rms(delta)
                yield dict(run=run,window=window,low=lo,high=hi,n_per_level=len(a),
                           comparison="within_pairs" if lo==hi else "between_means",
                           q_deg=q,v_erpm=v,iq_A=iq)


def interpolation(rows):
    # Post-hoc transfer control. Never fit on 50 ERPM or on the tested run.
    for run in (1,2,3):
        for group in ("short","paired"):
            for direction in (["out"] if group=="short" else ["negative","positive"]):
                pool = [r for r in rows if r["name"]==group and r["run"] and
                        (group=="short" or r["key"][2]==direction)]
                for window in ("history","future"):
                    def collect(setting, test):
                        return np.stack([r[window][:,:3] for r in pool if r["key"][0]==setting and
                                         (r["run"]==run)==test])
                    low, high = [collect(i,False).mean(0) for i in (40,70)]
                    truth = collect(50,True)
                    for method, val in [("linear",(2*low+high)/3),("nearest40",low),
                                        ("seen50",collect(50,False).mean(0))]:
                        q,v,iq = pooled_rms(truth - val)
                        yield dict(run=run,group=group,direction=direction,window=window,method=method,
                                   test_n=len(truth),q_deg=q,v_erpm=v,iq_A=iq)


def draw_integrals(folder, run):
    events = read(folder/"events.csv")
    for row in read(folder/"trials.csv"):
        g = row["group"]
        if g not in ("out","return","sweep","reset"):
            continue
        rx = [r for r in events if r["trial"]==row["trial"] and r["phase"]=="response"]
        t = np.array([int(r["kernel_ns"]) for r in rx])
        v = np.array([float(r["speed_erpm"]) for r in rx])
        q = np.array([float(r["position_feedback_deg"]) for r in rx])
        def integrate(v):
            return np.sum(np.diff(t)*(v[1:]+v[:-1]))*.5e-9/14
        yield (g,run,q[-1]-q[0],integrate(v),integrate(np.sign(v)))
    for row in read(folder/"legs.csv"):
        val = float(row["integral_deg"])
        yield (row["group"],run,float(row["measured_change_deg"]),val,
               (float(row["half_bin_sensitivity_deg"])-val)/5)


def integral_table(root):
    rows = [r for j in range(1,4) for r in draw_integrals(root/f"round_{j}",j)]
    # Fit an additive signed-bin offset only on round 1, fixed-amplitude alternating motion.
    src = np.array([r[2:] for r in rows if r[:2]==("paired",1)])
    d,v,s = src.T
    b = (s@(d-v))/(s@s)
    for g in ("paired","amplitude","sweep","out","return","reset"):
        for run in (1,2,3,"all","later"):
            x = np.array([r[2:] for r in rows if r[0]==g and
                          (run=="all" or r[1]==run or (run=="later" and r[1]>1))])
            q,v,s = x.T
            def mae(c):
                return np.abs(v+c*s-q).mean()
            yield dict(group=g,run=run,n=len(x),raw_deg=mae(0),half_bin_deg=mae(5),
                       fit_erpm=b,fit_deg=mae(b))


def save(path, rows):
    rows = list(rows)
    s = io.StringIO()
    w = csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    path.write_bytes(s.getvalue().encode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repeats",type=Path)
    p.add_argument("initial",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    meta = json.loads((args.repeats/"audit.json").read_text())
    assert meta["raw_sha256"]=="1607177e53e02f484d7e74b8d955c1544b119a43734e1cb4b22eee859814d1cc"
    assert json.loads((args.initial/"audit.json").read_text())["complete_sha256"]==(
        "9993d79d3705061bcc54cc59d76c1d64edf40810007e0cd9de1f38534f2c5084")
    rows = list(examples(args.initial,0))
    for run in (1,2,3):
        rows.extend(examples(args.repeats/f"round_{run}",run))
    assert len(rows)==156
    args.out.mkdir(exist_ok=False,parents=True)
    save(args.out/"p24_bench.csv",(r for g in ("short","paired","amplitude") for r in compare(rows,g)))
    save(args.out/"p24_contrasts.csv",contrasts(rows))
    save(args.out/"p24_interpolation.csv",interpolation(rows))
    save(args.out/"p24_integral.csv",integral_table(args.repeats))
    print("PASS 12 pilot, 36 out, 72 fixed span, 36 varying span")


if __name__ == "__main__":
    main()
