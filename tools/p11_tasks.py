"""Gate A, training fold only. Comparison units are parents and matched pairs."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np
from p11_family import WORK, ROOT, load, rms, digest


def table(filename, rows):
    path = ROOT/"results"/("p11_"+filename+".csv")
    with path.open("w", newline="",encoding="utf-8") as f:
        out = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})


def gate(name):
    data = load(name, True)
    with np.load(WORK/f"{name}_wide.npz") as wide:
        g1 = wide["G1"]
    with np.load(WORK/f"{name}_physics.npz") as phys:
        g0 = phys["G0"]
    pid, rx, plan, gain = [data[k] for k in ("parent","rx","plan","gain")]
    cost = lambda y: rms(y-data["ref"][:,None])
    J = cost(data["labels"])
    actions = [cost(x).argmin(1) for x in (g0,g1)]
    losses = np.stack([J[np.arange(len(J)),a]-J.min(1) for a in actions])
    law = np.array(["PD","PID","cascade","PID"])[np.arange(len(J))%8//2]
    outputs = []
    for task in range(1,5):
        ix = pid%4 == task-1
        tol = np.quantile(abs(data["aa"][ix]),.95)
        for servo in ("all","PD","PID","cascade"):
            mask = ix & ((law==servo) if servo!="all" else True)
            ids = pid[mask]
            n = len(np.unique(ids))
            a = J[mask]
            cnt = len(a)
            h = a.mean(0).min()-a.min(1).mean()
            aa = data["aa"][mask].reshape(n,-1).mean(1)
            mdd = 2.8*np.std(aa,ddof=1)/np.sqrt(n)
            g = losses[:,mask].mean(1)
            pair = rx[mask].reshape(-1,2,*rx.shape[1:])
            du = plan[mask,1:]-plan[mask,:1]
            singular = np.linalg.svd(du,compute_uv=False)
            rank = (singular>1e-7*singular[:,:1]).sum(1)
            same_menu = (plan[mask][::2]==plan[mask][1::2]).all((1,2))
            early = (pair[:,0,:-10]!=pair[:,1,:-10]).any((1,2))
            delta = abs(pair[:,0,-10:]-pair[:,1,-10:])
            unit = pair[:,0,-1,6]
            threshold = np.zeros((len(unit),1,8))
            threshold[:,0,1] = 2*unit
            threshold[:,0,2] = 4000*unit
            threshold[:,0,5] = 200*unit
            strict = (delta==0).all((1,2)) & early & same_menu
            approx = (delta<=threshold+1e-12).all((1,2)) & early & same_menu
            for rule, match in (("strict",strict),("tolerance",approx)):
                winners = np.eye(7)[a.argmin(1)] if rule=="strict" else (a<=a.min(1,keepdims=True)+tol)
                share = (winners/winners.sum(1,keepdims=True)).mean(0)
                disagree = ~(winners[::2].astype(bool) & winners[1::2].astype(bool)).any(1)
                cnt_diff = int(disagree[match].sum())
                rate = cnt_diff/match.sum() if match.any() else None
                gates = [share.max()<=.50,h>=10*mdd,(g[1]-g[0])>=.2*h if h>0 else None,
                         rate>=.10 if rate is not None else None]
                verdict = ["NA" if x is None else "pass" if x else "fail" for x in gates]
                clip = data["clip"][mask]
                outputs.append(dict(split=name,task=task,firmware=servo,ties=rule,parents=n,histories=cnt,
                    pairs=cnt//2,same_menu_pairs=same_menu.sum(),matched_pairs=match.sum(),
                    matched_parents=np.unique(ids[::2][match]).size,different=cnt_diff,
                    different_frac=rate if rate is not None else "NA",tie_mrad=tol if rule!="strict" else 0,
                    max_share=max(share),**{f"opt_{k}":v for k,v in enumerate(share)},
                    best_fixed=a.mean(0).argmin(),fixed_mrad=a.mean(0).min(),oracle_mrad=a.min(1).mean(),
                    H_mrad=h,sd_AA_mrad=np.std(aa,ddof=1),MDD_mrad=mdd,G0_mrad=g[0],G1_mrad=g[1],
                    G1_minus_G0_mrad=g[1]-g[0],fraction_H=(g[1]-g[0])/h if h>0 else "NA",
                    none=(~clip.any(1)).sum(),still=clip[:,-1].sum(),recovered=(clip.any(1)&~clip[:,-1]).sum(),
                    cmd_rank_mean=rank.mean(),mean_dU_energy_rad2=np.sum(du**2,-1).mean(),
                    mean_TV_rad=np.abs(np.diff(du,axis=-1)).sum(-1).mean(),
                    A1=verdict[0],A2=verdict[1],A3=verdict[2],A4=verdict[3],
                    joint="pass" if all(v=="pass" for v in verdict) else "fail" if "fail" in verdict else "NA",
                    reason="no_matched_pair" if rate is None else ""))
    return outputs


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    for name in (["pilot"] if args.pilot else ["pilot","train"]):
        rows = gate(name)
        assert len(rows)==32
        table("tasks"+("_pilot" if name=="pilot" else ""),rows)
        for r in rows:
            if r["firmware"]=="all":
                print(*[r[k] for k in ("task","ties","parents","max_share","H_mrad","MDD_mrad",
                                       "G1_minus_G0_mrad","matched_pairs","different","A1","A2","A3","A4")])
