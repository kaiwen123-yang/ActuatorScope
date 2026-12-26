"""Reopen synthetic labels only after all three calibrated predictions have been sealed."""
from collections import defaultdict
import sys
import numpy as np
from scipy.stats import t

from core38 import D, SEEDS, read, write, load, sha, signed, checked, save
from separate_data38 import HOME, EVAL, AGES
from separate38 import GATES
from closed38 import pair,export

PRIMARY = ("q_mrad","shaft_Nm","action_shaft_Nm","external_mae_Nm")


def metrics(data,g,z,flag):
    # gate = one physical continuation probability per history, before seeing an action.
    p = data["gate"][:,GATES.index(g)] if g in GATES else flag.astype("d")
    y = data["off"]+(data["on"].astype("d")-data["off"])*p[:,None,None,None]
    diff = y-z
    rms = lambda a: np.sqrt((a*a).mean((1,2)))
    q = diff[...,3]*1000.
    tau = diff[...,4]
    effect = tau[:,1:]-tau[:,:1]
    return dict(q_mrad=pair(rms(q)),shaft_Nm=pair(rms(tau)),action_shaft_Nm=pair(rms(effect)),
                current_A=pair(rms(diff[...,5])),interaction_Nm=rms(effect[1::2]-effect[::2]),
                probability=p[1::2],baseline_probability=p[::2],
                false_positive=(p[::2]>=.5).astype(float),detected=(p[1::2]>=.5).astype(float),
                probability_error=(p[1::2]-flag[1::2])**2,
                prediction=data["ext"][1::2]*p[1::2],baseline_mae_Nm=abs(data["ext"][::2]*p[::2]))


def gather():
    manifests = {str(seed):read(HOME/f"lock_{seed}.json")for seed in SEEDS}
    for seed in SEEDS:
        m = manifests[str(seed)]
        assert m["inputs"]==sha(HOME/"inputs.json") and sha(D/"models"/f"joint_{seed}.pt")==m["model"]
        assert sha(HOME/f"calibration_{seed}.npz")==m["calibration"]
        assert set(m["files"])==set(EVAL)
        for tag,h in m["files"].items():
            assert h==sha(HOME/f"{tag}_{seed}.npz")
    write(HOME/"locked.json",manifests)
    descriptive,compare,delay,angles,byseed = [],[],[],[],[]
    for tag in EVAL:
        truth = checked(tag,"teacher",("z","truth"))
        target = truth["truth"].astype("d")
        pars = truth["z"]
        ext = np.where(pars[:,16]<160,pars[:,23],0.)
        flag = abs(ext)>0
        age = (160.-pars[1::2,16]).astype(int)
        assert len(target)==1024 and not flag[::2].any()
        sensitivity = []
        ok = []
        outcomes = defaultdict(list)
        for seed in SEEDS:
            y = load(HOME/f"{tag}_{seed}.npz")
            assert y["gate"].shape==(1024,len(GATES))
            sensitivity.append(y["share"][1::2])
            ok.append(y["valid"][1::2])
            for mode in (*GATES,"event_only"):
                z = metrics(y,mode,target,flag)
                z["external_mae_Nm"] = abs(z.pop("prediction")-ext[1::2])
                outcomes[mode].append(z)
                byseed.append(dict(group=tag,method=mode,seed=seed,**{k:z[k].mean()for k in PRIMARY}))
        for j,steps in enumerate([1,2,4,8]):
            x = np.stack(sensitivity)[:,:,j]
            valid = np.stack(ok)[:,:,j]
            angles.append(dict(group=tag,packets=steps,parents=len(age),seed_rows=x.size,nonzero=valid.sum(),
                pooled_mean_fraction=x.mean(),median_fraction=np.median(x[valid])if valid.any()else "",
                p10=np.quantile(x[valid],.10) if valid.any() else "",p90=np.quantile(x[valid],.90)if valid.any()else ""))
        methods = {g:{k:np.stack([v[k]for v in z]) for k in z[0]}for g,z in outcomes.items()}
        for mode,v in methods.items():
            stats = {k:float(y.mean())for k,y in v.items()}
            score = v["q_mrad"].mean(0)
            descriptive.append(dict(group=tag,method=mode,n=len(age),external=int(flag.sum()),**stats,
                      zero_Nm=abs(ext[1::2]).mean(),worst_q_mrad=float(score.max()),
                      near_tail_mrad=float(np.sort(score)[-int(np.ceil(.05*len(score))):].mean())))
            if tag in ("sep_moment","sep_combined","sep_dry","sep_multi","sep_mass"):
                assert np.isin(age,AGES).all()
                for j in AGES:
                    use = age==j
                    delay.append(dict(group=tag,method=mode,packets=j,n=int(use.sum()),
                                **{k:v[k][:,use].mean() for k in (*PRIMARY,"probability","detected")}))
        for other in ("joint","soft","magnitude"):
            for metric in PRIMARY:
                delta = methods[other][metric]-methods["evidence"][metric]
                d = delta.mean(0)
                width = t.ppf(1.-.025/96,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                compare.append(dict(group=tag,reference=other,metric=metric,n=len(d),family=96,
                      improvement=d.mean(),low=d.mean()-width,high=d.mean()+width,
                      good=int(d.mean()>width),bad=int(d.mean() < -width),
                      better=(d>1.e-9).sum(),worse=(d< -1.e-9).sum(),
                      seed1=delta[0].mean(),seed2=delta[1].mean(),seed3=delta[2].mean()))
    assert len(compare)==96 and len(descriptive)==72 and len(delay)==270
    for k,rows in [("separation",descriptive),("separation_test",compare),("separation_age",delay),
                   ("separation_columns",angles),("separation_seeds",byseed)]:
        export(HOME/f"{k}.csv",rows)
    print("scored",len(descriptive),len(compare),len(delay),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["after"]:
        from after38 import wait_stage
        wait_stage("separate")
    gather()
