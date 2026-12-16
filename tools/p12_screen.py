"""P12D. Summarize all tasks and lock thresholds before a separate development replay."""
import argparse
import json
from pathlib import Path
import numpy as np
from p12_identify import OUT,sig
from p12_gate import table,FOLDS
from p11_family import digest
from p11_dag import record,now
from p12_gate_score import ci,bootstrap

METHODS = ("G0","cost8","GN1","GN4")


def fetch(fold,version):
    path = OUT/version
    a,b = FOLDS[fold]
    assert json.loads((path/f"{fold}.done").read_text())==dict(code=sig(),start=a,stop=b,exit=0)
    blocks = []
    for i in range(a,b,32):
        src = path/f"{i:04}.npz"
        assert json.loads(src.with_suffix(".done").read_text())==dict(code=sig(),digest=digest(src),exit=0)
        with np.load(src,allow_pickle=False) as f:
            blocks.append({k:f[k] for k in f.files})
    d = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    np.testing.assert_array_equal(d["parent"],np.arange(a,b).repeat(8))
    return d


def summarize(fold):
    rows,parents,locks = [],[],[]
    for version in ("original","excited"):
        d = fetch(fold,version)
        dev = d if fold!="repeat" else fetch("dev",version)
        for task in range(1,5):
            dm = dev["parent"]%4==task-1
            tol = np.quantile(abs(dev["aa"][dm]),.95)
            fixed = dev["J"][dm].mean(0).argmin()
            locks.append(dict(program=version,task=task,tie_mrad=tol,fixed=int(fixed)))
            for lane,law in enumerate(("PD","PID-A","cascade","PID-B","all")):
                ix = (d["parent"]%4==task-1)&((np.arange(len(d["J"]))//2%4==lane) if lane!=4 else True)
                J = d["J"][ix]
                ids = d["parent"][ix]
                n = len(np.unique(ids))
                group = lambda x:x.reshape(n,-1).mean(1)
                excess = J-J.min(1,keepdims=True)
                H = excess.mean(0).min()
                aa = group(d["aa"][ix])
                mdd = 2.80*aa.std(ddof=1)/np.sqrt(n)
                draws = np.random.default_rng(111217).integers(n,size=(10000,n))
                forced = excess.reshape(-1,2,7).mean(1).min(1)
                for lag in (0,16,24):
                    pick = lambda s:d[f"{s}_{lag}"][ix,0].astype(int)
                    R = lambda s:excess[np.arange(len(J)),pick(s)]
                    stats = {}
                    for name in METHODS:
                        # Pair resampling re-estimates the best fixed action,
                        # ensuring uncertainty in H is retained.
                        z = group(R("G1")-R(name))
                        stats[name] = z
                    for q,rule in enumerate(("strict","tolerance")):
                        mask = d[f"match_{lag}"][ix[::2],q]
                        hits = (np.eye(7)[J.argmin(1)].astype(bool) if q==0 else excess<=tol)
                        share = (hits/hits.sum(1,keepdims=True)).mean(0)
                        diff = ~(hits[::2]&hits[1::2]).any(1)
                        num = (mask&diff).reshape(n,-1).sum(1)
                        den = mask.reshape(n,-1).sum(1)
                        ratio = num.sum()/den.sum() if den.sum() else None
                        samples = bootstrap([num,den,*[group(x) for x in excess.T],*stats.values()],draws)
                        valid = samples[:,1]>0
                        rlo,rhi = ci(samples[valid,0]/samples[valid,1])
                        Hs = samples[:,2:9].min(1)/n
                        for mi,name in enumerate(METHODS):
                            change = stats[name]
                            margin = change.mean()-.2*H
                            lo,hi = ci(samples[:,9+mi]/n-.2*Hs)
                            checks = [share.max()<=.5,H>=10*mdd,margin>=0 if H>0 else None,
                                      ratio>=.1 if ratio is not None else None]
                            verdict = ["NA" if x is None else "pass" if x else "fail" for x in checks]
                            attrs = d[f"{name}_{lag}"][ix]
                            rows.append(dict(split=fold,program=version,law=law,lag_ms=lag,task=task,
                                model=name,rule=rule,parents=n,histories=len(J),max_share=share.max(),
                                H_mrad=H,MDD_mrad=mdd,fixed_on_dev=fixed,fixed_loss=excess[:,fixed].mean(),
                                G1_regret=R("G1").mean(),regret=R(name).mean(),position_mrad=attrs[:,3].mean(),
                                effect_mrad=attrs[:,4].mean(),fit=attrs[:,1].mean(),
                                A3_difference=change.mean(),A3_margin=margin,A3_lo=lo,A3_hi=hi,
                                pairs=len(mask),matched=mask.sum(),matched_parents=(den>0).sum(),different=num.sum(),
                                A4_fraction=ratio if ratio is not None else "NA",A4_lo=rlo,A4_hi=rhi,
                                forced_mrad=forced[mask].mean() if mask.any() else "NA",
                                **{f"A{i+1}":k for i,k in enumerate(verdict)},
                                joint="pass" if all(x=="pass" for x in verdict) else "fail" if "fail" in verdict else "NA"))
                        if law=="all" and q==1:
                            costs = {key:group(R(key)) for key in ("G1",*METHODS)}
                            by_gain = excess.reshape(n,-1,7).mean(1)
                            for i,pid in enumerate(np.unique(ids)):
                                parents.append(dict(parent=pid,program=version,task=task,lag_ms=lag,matched=den[i],
                                    different=num[i],**{s:v[i] for s,v in costs.items()},
                                    **{f"loss{k}":x for k,x in enumerate(by_gain[i])}))
    assert len(rows)==960
    if fold=="dev":
        record(OUT/"gate.lock",dict(code=sig(),score=digest(Path(__file__)),ties=locks,
               main="GN4",lags=[0,16,24],designs=["original","excited"],created=now()))
    if fold=="repeat":
        lock = json.loads((OUT/"gate.lock").read_text())
        assert lock["ties"]==locks and lock["code"]==sig() and lock["score"]==digest(Path(__file__))
    table("screen_"+fold,rows)
    table("screen_"+fold+"_parents",parents)
    for r in rows:
        if r["program"]=="excited" and r["model"]=="GN4" and r["law"]=="all" and r["rule"]=="tolerance":
            print(r["task"],r["lag_ms"],r["joint"],round(r["A3_margin"],3),
                  r["different"],r["matched"],r["A4_fraction"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fold",choices=["pilot","dev","repeat"])
    summarize(p.parse_args().fold)
