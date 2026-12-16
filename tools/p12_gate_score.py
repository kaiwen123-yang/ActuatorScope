"""Task screens, leave no unmatched case out of the denominator of A1-A3."""
import argparse
import numpy as np
from p12_gate import W,LAGS,FOLDS,collect,table
from p11_family import digest
from p11_dag import record

def bootstrap(totals,inds):
    batch = np.stack(totals,1)
    weights = np.bincount((inds+np.arange(len(inds))[:,None]*len(batch)).ravel(),
                          minlength=inds.size).reshape(inds.shape)
    return weights@batch

def ci(x):
    x = x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]) if len(x) else ("NA","NA")


def score(fold):
    z = collect(fold)
    dev = z if fold!="repeat" else collect("dev")
    rows,details = [],[]
    for task in range(4):
        tol = np.quantile(abs(dev["aa"][dev["parent"]%4==task]),.95)
        for slot,law in enumerate(("PD","PID-A","cascade","PID-B","all")):
            mask = (z["parent"]%4==task)&((np.arange(len(z["parent"]))%8//2==slot) if slot<4 else True)
            ids = z["parent"][mask]
            n = len(np.unique(ids))
            w = len(ids)//n
            J = z["J"][mask]
            best = J.min(1)
            h = J.mean(0).min()-best.mean()
            aa = z["aa"][mask].reshape(n,w).mean(1)
            mdd = 2.8*aa.std(ddof=1)/np.sqrt(n)
            fixed = J.mean(0).argmin()
            forced = J.reshape(-1,2,7).mean(1).min(1)-best.reshape(-1,2).mean(1)
            assert forced.min()>-1e-8
            clip = z["clip"][mask]
            draws = np.random.default_rng(111217).integers(0,n,(10000,n))
            for li,lag in enumerate(LAGS):
                m,approx,r0,r1,pos0,pos1 = z["lag"][mask,li].T
                byparent = (r1-r0).reshape(n,w).mean(1)
                lo,hi = ci(byparent[draws].mean(1))
                for label,pairmask in (("strict",m),("tolerance",approx)):
                    hit = pairmask[::2].astype(bool)
                    winner = np.eye(7)[J.argmin(1)] if label=="strict" else (J<=best[:,None]+tol)
                    shares = (winner/winner.sum(1,keepdims=True)).mean(0)
                    flip = ~(winner[::2].astype(bool)&winner[1::2].astype(bool)).any(1)
                    den = hit.reshape(n,-1).sum(1)
                    num = (hit&flip).reshape(n,-1).sum(1)
                    ratio = num.sum()/den.sum() if den.sum() else None
                    sample = bootstrap([num,den],draws)
                    valid = sample[:,1]>0
                    rlo,rhi = ci(sample[valid,0]/sample[valid,1])
                    tests = [shares.max()<=.5,h>=10*mdd,(r1-r0).mean()>=.2*h if h>0 else None,
                             ratio>=.1 if ratio is not None else None]
                    decision = ["NA" if x is None else "pass" if x else "fail" for x in tests]
                    rows.append(dict(split=fold,task=task+1,law=law,extra_ms=lag,rule=label,parents=n,
                        histories=len(J),pairs=len(hit),matched_pairs=den.sum(),matched_parents=(den>0).sum(),
                        distinct_pairs=num.sum(),distinct_fraction=ratio if ratio is not None else "NA",
                        fraction_lo=rlo,fraction_hi=rhi,valid_draws=valid.sum(),
                        forced_if_matched_mrad=forced[hit].mean() if hit.any() else "NA",
                        forced_all_mrad=(forced*hit).mean(),max_share=shares.max(),
                        **{f"share_{k}":v for k,v in enumerate(shares)},fixed=fixed,
                        oracle_mrad=best.mean(),H_mrad=h,MDD_mrad=mdd,AA_sd_mrad=aa.std(ddof=1),
                        tie_mrad=tol if label=="tolerance" else 0,G0_mrad=r0.mean(),G1_mrad=r1.mean(),
                        diff_mrad=byparent.mean(),diff_lo=lo,diff_hi=hi,required_mrad=.2*h,
                        G0_position=pos0.mean(),G1_position=pos1.mean(),never=(~clip.any(1)).sum(),
                        recovered=(clip.any(1)&~clip[:,-1]).sum(),active=clip[:,-1].sum(),
                        **{f"A{i+1}":k for i,k in enumerate(decision)},
                        joint="pass" if all(x=="pass" for x in decision) else "fail" if "fail" in decision else "NA"))
                    if law=="all" and label=="tolerance":
                        print(task+1,lag,round(shares.max(),3),round(h,3),round(mdd,3),
                              round(byparent.mean()/h,3),num.sum(),den.sum(),decision,flush=True)
                        for i,pid in enumerate(np.unique(ids)):
                            j = slice(i*w,(i+1)*w)
                            m = slice(i*w//2,(i+1)*w//2)
                            details.append(dict(parent=pid,task=task+1,extra_ms=lag,matched=den[i],different=num[i],
                              H_at_fixed_mrad=(J[j,fixed]-best[j]).mean(),G0_mrad=r0[j].mean(),G1_mrad=r1[j].mean(),
                              common_loss_mrad=(forced*hit)[m].mean()))
    assert len(rows)==160
    table("gate_"+fold,rows)
    table("gate_"+fold+"_parents",sorted(details,key=lambda r:(r["parent"],r["extra_ms"])))
    if fold=="dev":
        record(W/"dev_rule.json",dict(source=digest(W/"dev.json"),script=digest(__import__("pathlib").Path(__file__)),
              lag_ms=list(LAGS),tie_mrad=[np.quantile(abs(z["aa"][z["parent"]%4==t]),.95) for t in range(4)]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold",choices=["pilot","dev","repeat"])
    score(parser.parse_args().fold)
