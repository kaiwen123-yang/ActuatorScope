"""Quantify the consequence of reinitializing a rollout from stored float32 estimates."""
import numpy as np
from p11_family import WORK, load, simulate
from p11_physics import history, select, refine
from p11_feedback import METHODS, project, run_anchor, targets, CUT
from p11_decide import rms, group, interval, IDX
from p11_tasks import table


def run():
    visible,hidden = load("validation"),load("validation",True)
    h,plan,gain,ref = [visible[k] for k in ("rx","plan","gain","ref")]
    n = len(h)
    with np.load(WORK/"validation_physics.npz") as f:
        rounded = (f["state"].astype(float),f["parameters"].astype(float))
        scores = f["score"][:,:4]
        cached = f["base"][:,:4]
    bank = select(h,"known",4)
    bank[::4] = refine(h,bank[::4])
    state = history(np.repeat(h,4,0),bank)[0]
    full = state.reshape(n,4,19),bank.reshape(n,4,16)
    for x,y in zip(full,rounded):
        np.testing.assert_array_equal(x.astype("f"),y)
    options = dict(rebuilt=full,state_float32=(rounded[0],full[1]),
                   params_float32=(full[0],rounded[1]),both_float32=rounded)
    state85,obs = run_anchor(hidden,visible)
    y85 = targets(hidden,state85,visible)
    fargs = scores,plan[:,:1,:CUT],plan[:,:,CUT:],gain,obs
    exact = project(*full,*fargs)
    rows,branch = [],[]
    for key,(x,p) in options.items():
        forecast = simulate(x.reshape(-1,19),p.reshape(-1,16),np.repeat(plan,4,0),np.repeat(gain,4,0))[0]
        forecast = forecast.reshape(n,4,7,200)
        if key=="rebuilt":
            np.testing.assert_array_equal(forecast.astype("f"),cached)
            unrounded = forecast
        drift = abs(forecast-unrounded)*1000
        pick = lambda a:rms(a[:,0]-ref[:,None]).argmin(1)
        j = 1000*rms(hidden["labels"]-ref[:,None])
        branch.append(dict(init=key,parents=128,histories=n,world_plans=n*28,
            max_delta_mrad=drift.max(),above_001=int((drift.max(-1)>.01).sum()),
            above_1=int((drift.max(-1)>1).sum()),changes_G0=int((pick(forecast)!=pick(unrounded)).sum()),
            G0_tracking_mrad=j[IDX,pick(forecast)].mean()))
        preds = project(x,p,*fargs)
        def values(y):
            e = y-y85
            choice = rms(y-1000*ref[:,None,CUT:]).argmin(1)
            cost = rms(y85-1000*ref[:,None,CUT:])
            return (rms(e).mean(1),rms(e[:,1:]-e[:,:1]).mean(1),
                    cost[IDX,choice]-cost.min(1),choice)
        for method in METHODS:
            pos,eff,reg,choice = values(preds[method])
            a,b,c,k = values(exact[method])
            base = values(preds["none"])[2]
            delta = group(reg-base)
            lo,hi = interval(delta)
            rows.append(dict(init=key,method=method,parents=128,histories=n,
                      position_mrad=pos.mean(),effect_mrad=eff.mean(),regret_mrad=reg.mean(),
                      regret_minus_none=delta.mean(),lo=lo,hi=hi,
                      changed_vs_rebuilt=int((choice!=k).sum()),
                      max_q_diff_mrad=abs(preds[method]-exact[method]).max()))
        print(key,branch[-1],flush=True)
    table("precision",branch)
    table("feedback_precision",rows)


if __name__=="__main__":
    run()
