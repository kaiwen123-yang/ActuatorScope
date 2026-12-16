"""P11. Development-only calibration check using already opened P09B parents.

The chosen action is fixed by mean-trajectory RMS. No neural or device claims.
Radius scales are constant, 1 mrad each. Report total and conditional costs.
"""
import argparse
import csv
import numpy as np
from p09_bank import predict, simulate, rms, digest, source, save, OUT, require
from p11_fork import joint_multiplier, gap_bound


def evaluate(model, y, ref, truth):
    # Independent unit in this example is one parent, not one plan.
    cal = np.arange(0, 128, 2)
    score = np.arange(1, 128, 2)
    err = y - truth
    a = rms(err[:, 0])
    d = rms(err[:, 1:] - err[:, :1])
    radius = joint_multiplier(a[cal], d[cal], coverage=.90)
    # Exploratory after seeing the strict rule abstain: calibrate RMS gaps directly.
    # Simultaneous across all alternatives to the original command, in mrad.
    chat = rms(y[cal]-ref[cal,None])
    creal = rms(truth[cal]-ref[cal,None])
    residual = chat - creal
    gap_radius = joint_multiplier(np.zeros(len(cal)),
                                  np.abs(residual[:,1:]-residual[:,:1]))
    # The full decision is a function of calibrated radius, predictions and plan only.
    pred = y[score]
    e = 1000 * (pred[:, :1] - ref[score, None])
    delta = 1000 * (pred[:, 1:] - pred[:, :1])
    gap = np.mean(delta*(2*e + delta), axis=-1)
    bound = gap_bound(e, delta, radius, radius)
    lo = np.column_stack([np.zeros(len(score)), gap-bound])
    hi = np.column_stack([np.zeros(len(score)), gap+bound])
    cost_hat = rms(pred-ref[score, None])
    np.testing.assert_allclose(gap, cost_hat[:, 1:]**2 - cost_hat[:, :1]**2,
                               atol=1.e-8, rtol=1.e-8)
    j = cost_hat.argmin(1)
    where = (np.arange(len(j)), j)
    others = lo.copy()
    others[where] = np.inf
    win = hi[where] < others.min(1)
    # Fallback to 0 in this offline illustration only. Never a hardware default.
    use = win | (j == 0)
    exec_j = np.where(use, j, 0)
    gap_hat = cost_hat - cost_hat[:,:1]
    rad = np.full_like(gap_hat, gap_radius)
    rad[:, 0] = 0.
    rivals = gap_hat - rad
    rivals[where] = np.inf
    direct_win = (gap_hat+rad)[where] < rivals.min(1)
    beats_anchor = (gap_hat+rad)[where] < 0
    direct_j = np.where(direct_win, j, 0)
    improve_j = np.where(beats_anchor, j, 0)
    true_cost = rms(truth[score]-ref[score, None])
    direct_inside = (np.abs(gap_hat - (true_cost-true_cost[:,:1])) <= rad+1.e-9).all(1)
    true_gap = true_cost[:, 1:]**2 - true_cost[:, :1]**2
    inside = (a[score] <= radius) & (d[score] <= radius).all(1)
    bounded = (np.abs(true_gap-gap) <= bound+1.e-8).all(1)
    require(np.all(~inside | bounded), "squared gap bound violated")
    regret = true_cost[where] - true_cost.min(1)
    require(not np.any(win & bounded & (regret > 1.e-9)), "invalid certificate")
    require(not np.any(direct_win & direct_inside & (regret>1.e-9)), "direct winner")
    worse_than_anchor = true_cost[where] > true_cost[:,0]+1.e-9
    require(not np.any(beats_anchor & direct_inside & worse_than_anchor), "anchor comparison")
    fallback_loss = true_cost[np.arange(len(j)),exec_j] - true_cost.min(1)
    return dict(model=model,cal_parents=len(cal),eval_parents=len(score),radius_mrad=radius,
                simultaneous_covered=int(inside.sum()),gap_covered=int(bounded.sum()),
                winner_certified=int(win.sum()),wrong_certified=int((win & (regret>1.e-9)).sum()),
                conditional_regret_mrad=float(regret[win].mean()) if win.any() else 'NA',
                anchor_chosen=int((j==0).sum()),actual_switch_to_anchor=int((~use).sum()),
                ungated_regret_mrad=float(regret.mean()),gated_regret_mrad=float(fallback_loss.mean()),
                ungated_tracking_mrad=float(true_cost[where].mean()),
                gated_tracking_mrad=float(true_cost[np.arange(len(j)),exec_j].mean()),
                direct_radius_mrad=float(gap_radius),
                direct_covered=int(direct_inside.sum()),
                direct_winners=int(direct_win.sum()),
                direct_wrong=int((direct_win & (regret>1.e-9)).sum()),
                direct_total_regret_mrad=float((true_cost[np.arange(len(j)),direct_j]-true_cost.min(1)).mean()),
                better_than_anchor_accepted=int(beats_anchor.sum()),
                worse_than_anchor_accepted=int((beats_anchor & worse_than_anchor).sum()),
                anchor_rule_total_regret_mrad=float((true_cost[np.arange(len(j)),improve_j]-true_cost.min(1)).mean()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--write', action='store_true')
    args=p.parse_args()
    (u,*params),r,meta=source()
    save('inputs', meta, False)
    truth,rx=simulate((u,params))
    with (OUT/'p09_new_parents.csv').open(encoding='utf-8') as f:
        audit=[x for x in csv.DictReader(f) if x['age_ms']=='1']
    require([digest(a.T) for a in truth]==[a['q_sha256'] for a in audit],"q hashes")
    rows=[evaluate(key,y,r.T,truth.astype(float))
          for key,y,*_ in predict(u,rx,r.T,args.workers)]
    path=OUT/'p11_coverage.csv'
    if args.write:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    with path.open(encoding='utf-8') as f:
        stored=list(csv.DictReader(f))
    require(len(stored)==len(rows)==5,"rows")
    for a,b in zip(stored,rows):
        require(a.keys()==b.keys(),"schema")
        for k,v in b.items():
            if isinstance(v,str):
                require(a[k]==v,k)
            else:
                np.testing.assert_allclose(float(a[k]),v,rtol=1.e-6,atol=1.e-8)
    print("PASS: five policies, same opened 64 calibration + 64 evaluation parents. "
          "Calibration pipeline check only.")


if __name__=='__main__':
    main()
