"""Fresh packet gate statistics. Resample parents, including all eight records."""
import argparse
import json
from pathlib import Path
import numpy as np
from p13_duty import W,MODES,FOLDS,signature,table,digest
from p11_dag import record


def read(mode,fold):
    a,b = FOLDS[fold]
    path = W/mode
    meta = json.loads((path/(fold+".done")).read_text())
    assert meta==dict(first=a,stop=b,code=signature(),mode=mode,exit=0)
    data=[]
    for i in range(a,b,16):
        f=path/f"{i}.npz"
        assert json.loads(f.with_suffix(".done").read_text())==dict(code=signature(),mode=mode,sha=digest(f),exit=0)
        with np.load(f,allow_pickle=False) as item:
            data.append({k:item[k] for k in item.files})
    out = {k:np.concatenate([x[k] for x in data]) for k in data[0]}
    assert np.array_equal(out["parent"],np.arange(a,b).repeat(8))
    return out


def intervals(values):
    return np.quantile(values,[.025,.975]) if len(values) else ("NA","NA")


def stats(data,mode,fold,t,law,band):
    a=data
    mask = (a["parent"]%4==t)&((np.arange(len(a["J"]))%8//2==law) if law<4 else True)
    pid = a["parent"][mask]
    n = len(np.unique(pid))
    J = a["J"][mask]
    reg = J-J.min(1,keepdims=True)
    H = reg.mean(0).min()
    G = lambda x:x.reshape(n,-1).mean(1)
    loss = {m:reg[np.arange(len(J)),a[m][mask].astype(int)] for m in ("GN4","cold","G1")}
    diff = loss["G1"]-loss["GN4"]
    mdd = 2.8*G(a["aa"][mask]).std(ddof=1)/np.sqrt(n)
    forced = reg.reshape(-1,2,7).mean(1).min(1)
    draws = np.random.default_rng(111217).integers(n,size=(10000,n))
    freq = np.bincount((draws+n*np.arange(10000)[:,None]).ravel(),minlength=draws.size).reshape(-1,n)/n
    diffboot = freq@G(diff)-(freq@np.stack([G(v) for v in reg.T],1)).min(1)*.2
    lo,hi = intervals(diffboot)
    cold = G(loss["cold"]-loss["GN4"])
    cl,ch = intervals(freq@cold)
    records = []
    parents = []
    for k,rule in enumerate(("strict","tolerance")):
        matched = a["match"][mask[::2],k]
        hit = np.eye(7,dtype=bool)[J.argmin(1)] if k==0 else reg<=band
        switch = ~(hit[::2]&hit[1::2]).any(1)
        share = (hit/hit.sum(1,keepdims=True)).mean(0)
        num = (switch&matched).reshape(n,-1).sum(1)
        den = matched.reshape(n,-1).sum(1)
        ratio = num.sum()/den.sum() if den.sum() else None
        valid = freq@den>0
        low,high = intervals((freq@num)[valid]/(freq@den)[valid])
        test = [share.max()<=.5,H>=10*mdd,diff.mean()>=.2*H if H>0 else None,
               ratio>=.1 if ratio is not None else None]
        flags = ["NA" if q is None else "pass" if q else "fail" for q in test]
        result = "pass" if flags==["pass"]*4 else ("fail" if "fail" in flags else "NA")
        heat = a["heat"][mask]
        limit = a["torque_limit"][mask]
        records.append(dict(fold=fold,mode=mode,task=t+1,law=["PD","PID-A","cascade","PID-B","all"][law],
                rule=rule,parents=n,histories=len(pid),pairs=len(matched),matched=matched.sum(),
                matching_parents=(den>0).sum(),conflicts=num.sum(),rate=ratio if ratio is not None else "NA",
                rate_lo=low,rate_hi=high,draws=valid.sum(),max_share=share.max(),H=H,MDD=mdd,
                tie=band if k else 0.,fixed=reg.mean(0).argmin(),**{m:v.mean() for m,v in loss.items()},
                A3_diff=diff.mean(),margin=diff.mean()-.2*H,margin_lo=lo,margin_hi=hi,
                cold_minus_GN4=cold.mean(),cold_lo=cl,cold_hi=ch,
                mean_forced=forced[matched].mean() if matched.any() else "NA",
                exposure_gap=np.abs(heat[::2]-heat[1::2]).mean(),
                exposure_error=np.abs(heat-a["estimate"][mask]).mean(),
                limit_gap_Nm=np.abs(limit[::2]-limit[1::2]).mean(),min_fresh=a["fresh"][mask].min(),
                clipped=a["stress"][mask].sum(),max_abs_rad=a["max_abs"][mask].max(),
                **{f"A{i+1}":f for i,f in enumerate(flags)},joint=result))
        if law==4:
            for i,p in enumerate(np.unique(pid)):
                parents.append(dict(fold=fold,mode=mode,task=t+1,rule=rule,parent=p,matched=den[i],conflicts=num[i],
                        **{m:v[pid==p].mean() for m,v in loss.items()},
                        **{f"j{j}":reg[pid==p,j].mean() for j in range(7)}))
    return records,parents


def score(fold):
    rows,parents,locks=[],[],[]
    for mode in MODES:
        d = read(mode,fold)
        train = d if fold!="repeat" else read(mode,"dev")
        for t in range(4):
            band = np.quantile(abs(train["aa"][train["parent"]%4==t]),.95)
            locks.append(dict(mode=mode,task=t+1,band=band))
            for law in range(5):
                row,detail = stats(d,mode,fold,t,law,band)
                rows.extend(row)
                parents.extend(detail)
            r = rows[-1]
            print(mode,t+1,r["joint"],r["conflicts"],r["matched"],"A1/H/MDD/A3/limit",
                *[round(r[x],4) for x in ("max_share","H","MDD","margin","limit_gap_Nm")])
    if fold=="dev":
        record(W/"gate_lock.json",dict(code=signature(),score=digest(Path(__file__)),bands=locks))
    if fold=="repeat":
        assert json.loads((W/"gate_lock.json").read_text())==dict(code=signature(),score=digest(Path(__file__)),bands=locks)
    table("duty_"+fold,rows)
    table("duty_"+fold+"_parents",parents)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("fold",choices=FOLDS)
    score(cli.parse_args().fold)
