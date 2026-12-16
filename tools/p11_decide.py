"""P11: parent-level scores and risk on a development fold. Never loads confirmation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fork.data import tensors
from fork.model import ForkFormer, VARIANTS
from p11_train import SEEDS, RUN, predict, fingerprint, batches
from p11_family import WORK, digest, load
from p11_fork import gap_bound, rms, joint_multiplier
from p11_tasks import table

GRAY = ("G0","G1","G2","G3","G4","wide2","wide6","AT","grid27","cross36","dense36")
RISK = ("fork","transformer","static","gru","naid","no_bias")
SPLITS = ("validation","calibration")
N = 128
IDX = np.arange(8*N)
DRAW = np.random.default_rng(111217).integers(0,N,(10000,N))


def hash_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a,"<f4").tobytes())
    return h.hexdigest()


def group(v):
    return np.asarray(v).reshape(N,8).mean(1)


def interval(v):
    return np.quantile(v[DRAW].mean(1),[.025,.975])


def gray(split):
    with np.load(WORK/f"{split}_wide.npz") as a, np.load(WORK/f"{split}_physics.npz") as b:
        for name in GRAY:
            yield name,1000.*(a[name] if name in a else b[name]).astype(float)
        if split!="train":
            y = b["base"].astype(float)*1000
            for count in (4,8):
                w = 1/(1+10*b["score"][:,:count].astype(float))
                w /= w.sum(1,keepdims=True)
                yield f"mix{count}", (w[:,:,None,None]*y[:,:count]).sum(1)


def fixed_policy():
    with np.load(WORK/"train.npz") as tr:
        j = rms(1000*(tr["labels"]-tr["ref"][:,None]))
        task = tr["parent"]%4
        base = [j[task==t].mean(0).argmin() for t in range(4)]
        rows = []
        for name,y in gray("train"):
            pick = rms(y-1000*tr["ref"][:,None]).argmin(1)
            v = j[np.arange(len(task)),pick]
            rows.append(dict(model=name,parents=512,tracking_mrad=v.mean(),
                             regret_mrad=(v-j.min(1)).mean()))
    fallback = min(rows,key=lambda x:x["tracking_mrad"])["model"]
    print("frozen",base,fallback)
    return np.asarray(base),fallback,rows


def freeze(steps):
    """Write forecasts for both splits before reading any calibration targets."""
    path = RUN/f"score_{steps}"
    path.mkdir(exist_ok=True)
    sig = fingerprint()
    fixed,fallback,training = fixed_policy()
    inputs = tensors("calibration","cuda")
    lock = []
    curves = []
    for name in VARIANTS:
        for seed in SEEDS:
            folder = RUN/f"{name}_{seed}_{steps}"
            m = json.loads((folder/"train.done").read_text())
            assert m["step"]==steps and m["inputs_sha"]==sig and m["exit_code"]==0
            assert m["sample_sha"]==hashlib.sha256(batches(seed,steps).astype("<i8").tobytes()).hexdigest()
            for f,h in m["outputs"].items():
                assert digest(folder/f)==h,(name,seed,f)
            checkpoints = json.loads((folder/"curve.json").read_text())
            assert len(checkpoints)==steps//500 and checkpoints[-1]["step"]==steps
            for x in checkpoints:
                curves.append(dict(model=name,seed=seed,**x))
            net = ForkFormer(name).cuda()
            ckpt = torch.load(folder/"best.pt",map_location="cuda",weights_only=True)
            assert m["best_step"]==ckpt["step"]
            net.load_state_dict(ckpt["model"])
            vfile = folder/"validation.npz"
            with np.load(vfile) as data:
                assert data["y"].shape==(N*8,7,200)
                assert all(np.isfinite(data[k]).all() for k in data.files)
            cal = "NA"
            if name in RISK:
                prediction = path/f"{name}_{seed}.npz"
                y,ra,rd,w = predict(net,inputs)
                assert np.isfinite(y).all() and min(ra.min(),rd.min())>0
                cal = hash_arrays(y,ra,rd)
                if prediction.exists():
                    with np.load(prediction) as old:
                        assert hash_arrays(old["y"],old["ra"],old["rd"])==cal
                else:
                    np.savez(prediction,y=y,ra=ra,rd=rd)
            lock.append(dict(model=name,seed=seed,parameters=m["parameters"],
                         best_step=m["best_step"],updates=steps,seconds=checkpoints[-1]["seconds"],
                         peak_MiB=max(x["peak_MiB"] for x in checkpoints),sample_sha=m["sample_sha"],
                         inputs_sha=sig,weights_sha=digest(folder/"best.pt"),
                         validation_sha=digest(vfile),calibration_sha=cal))
    manifest = dict(inputs=sig,fixed=fixed.tolist(),fallback=fallback,models=lock,
                    sources={f.name:digest(f) for split in SPLITS for f in (
                         WORK/f"{split}.npz",WORK/f"{split}_wide.npz",WORK/f"{split}_physics.npz")})
    key = path/"lock.json"
    if key.exists():
        assert json.loads(key.read_text())==manifest
    else:
        with key.open("x") as f:
            json.dump(manifest,f,indent=2)
    table(f"train{steps}_lock",lock)
    table(f"train{steps}_curve",curves)
    table(f"train{steps}_fallback",training)
    print("locked",len(lock),"predictions",digest(key))


def differences(y,truth,ref):
    cost = rms(y-ref[:,None])
    j = rms(truth-ref[:,None])
    err = y-truth
    use = cost.argmin(1)
    true = j[IDX,use]
    return dict(position=rms(err).mean(1),anchor=rms(err[:,0]),
                effect=rms(err[:,1:]-err[:,:1]).mean(1),tracking=true,
                regret=true-j.min(1),wrong=(true-j.min(1)>1e-8).astype(float))


def check_risk(tag,seed,ys,scales,truth,ref,fallback,learned):
    """Calibrate on entire parents. Validation already selected checkpoints."""
    pred = [rms(y-r[:,None]) for y,r in zip(ys,ref)]
    true = [rms(y-r[:,None]) for y,r in zip(truth,ref)]
    picks = [x.argmin(1) for x in pred]
    residual = [p-j for p,j in zip(pred,true)]
    a = [rms(y[:,0]-t[:,0]) for y,t in zip(ys,truth)]
    d = [rms((y[:,1:]-y[:,:1])-(t[:,1:]-t[:,:1])) for y,t in zip(ys,truth)]
    ix = picks[0]
    action = (IDX,ix)
    best = true[0].min(1)
    raw = true[0][action]-best
    fb = fallback[0]
    gap_hat = pred[0]-pred[0][:,:1]
    assert len(fb)==8*N
    def joint(x):
        return x.reshape(N,-1).all(1)
    def bounds(method, score, inside, winner, widths, unit, threshold):
        take = np.where(winner,ix,fb)
        actual = true[0][IDX,take]
        conditional = raw[winner]
        loss = actual-best
        interval_lo,interval_hi = interval(group(loss-raw))
        cover = joint(inside)
        if method in ("double","constant","direct"):
            assert not np.any((raw>1e-7)&winner&np.repeat(cover,8))
        if method=="beat_gray":
            assert not np.any((true[0][action]>true[0][IDX,fb]+1e-7)&winner&np.repeat(cover,8))
        return dict(model=tag,seed=seed,policy=method,cal_parents=N,validation_parents=N,
            histories=len(ix),score_type=score,rank=117 if method!="none" else "NA",
            threshold=threshold,covered_parents=int(cover.sum()) if method!="none" else "NA",
            coverage=cover.mean() if method!="none" else "NA",mean_width=widths,
            width_unit=unit,accepted=int(winner.sum()),accepted_parents=int(winner.reshape(N,8).any(1).sum()),
            accepted_wrong=int((conditional>1e-8).sum()) if len(conditional) else "NA",
            conditional_regret_mrad=conditional.mean() if len(conditional) else "NA",
            accepted_worse_gray=int(((true[0][action]>true[0][IDX,fb]+1e-8)&winner).sum()) if winner.any() else "NA",
            rejected=int((~winner).sum()),actual_switch=int((take!=ix).sum()),
            tracking_mrad=actual.mean(),regret_mrad=loss.mean(),q95_regret_mrad=np.quantile(loss,.95),
            change_vs_raw_mrad=(loss-raw).mean(),lower95=interval_lo,upper95=interval_hi)
    def cert(gap,width):
        rivals = gap-width
        rivals[action] = np.inf
        return (gap+width)[action]<rivals.min(1)
    yield bounds("none","NA",np.ones(len(ix),bool),np.ones(len(ix),bool),"NA","NA","NA")
    for mode in (["constant","double"] if learned else ["constant"]):
        ra,rd = zip(*scales) if mode=="double" else ([np.ones_like(x) for x in a],
                                                       [np.ones_like(x) for x in d])
        mult = joint_multiplier((a[1]/ra[1]).reshape(N,8),(d[1]/rd[1]).reshape(N,8,6))
        A,D = mult*ra[0],mult*rd[0]
        inside = (a[0]<=A)&(d[0]<=D).all(1)
        e = ys[0][:,:1]-ref[0][:,None]
        shift = ys[0][:,1:]-ys[0][:,:1]
        width = gap_bound(e,shift,A[:,None],D)
        gap = pred[0]**2-pred[0][:,:1]**2
        truth_gap = true[0]**2-true[0][:,:1]**2
        assert np.all(~inside | (np.abs(truth_gap[:,1:]-gap[:,1:])<=width+1e-7).all(1))
        win = cert(gap,np.column_stack([np.zeros(len(ix)),width]))
        yield bounds(mode,"anchor_delta",inside,win,2*width.mean(),"mrad2",mult)
    deviations = [abs(x[:,1:]-x[:,:1]) for x in residual]
    q = joint_multiplier(np.zeros(N),deviations[1].reshape(N,8,6))
    w = np.full_like(gap_hat,q)
    w[:,0] = 0
    yield bounds("direct","all_RMS_gaps",(deviations[0]<=q).all(1),cert(gap_hat,w),2*q,"mrad",q)
    diff = [abs(x[IDX,i]-x[IDX,j]) for x,i,j in zip(residual,picks,fallback)]
    q = joint_multiplier(np.zeros(N),diff[1].reshape(N,8))
    accepted = pred[0][action]+q < pred[0][IDX,fb]
    yield bounds("beat_gray","selected_minus_gray",diff[0]<=q,accepted,2*q,"mrad",q)


def score(steps):
    path = RUN/f"score_{steps}"
    lock = json.loads((path/"lock.json").read_text())
    assert lock["inputs"]==fingerprint()
    assert all(digest(WORK/f)==h for f,h in lock["sources"].items())
    # Calibrated and validation folds are never concatenated for scoring.
    truth, ref = [], []
    for i,name in enumerate(SPLITS):
        with np.load(WORK/f"{name}.npz") as src:
            assert np.array_equal(src["parent"],np.repeat(np.arange(N)+512+N*i,8))
            truth.append(1000*src["labels"])
            ref.append(1000*src["ref"])
    phys = [dict(gray(s)) for s in SPLITS]
    fallback = [rms(a[lock["fallback"]]-b[:,None]).argmin(1) for a,b in zip(phys,ref)]
    risk, details, pairs, pilots = [],[],[],{}
    def add(name,seed,y,scales=None):
        values = differences(y[0],truth[0],ref[0])
        pilots.setdefault(name,[]).append({k:group(x) for k,x in values.items()})
        if len(y)==2:
            risk.extend(check_risk(name,seed,y,scales,truth,ref,fallback,scales is not None))
        for t in range(5):
            mask = (IDX//8)%4==t-1 if t else IDX>=0
            details.append(dict(model=name,seed=seed,task=t,parents=mask.sum()//8,
                        histories=mask.sum(),**{k:np.mean(x[mask]) for k,x in values.items()},
                        q95_effect=np.quantile(values["effect"][mask],.95),
                        q95_position=np.quantile(values["position"][mask],.95),
                        q95_regret=np.quantile(values["regret"][mask],.95)))
    for name in phys[0]:
        add(name,0,[a[name] for a in phys])
    for row in lock["models"]:
        name,seed = row["model"],row["seed"]
        src = RUN/f"{name}_{seed}_{steps}"/"validation.npz"
        assert digest(src)==row["validation_sha"]
        with np.load(src) as data:
            vals = [tuple(data[k].astype(float) for k in ("y","ra","rd"))]
        if row["calibration_sha"]!="NA":
            with np.load(path/f"{name}_{seed}.npz") as data:
                vals.append(tuple(data[k].astype(float) for k in ("y","ra","rd")))
                assert hash_arrays(*vals[-1])==row["calibration_sha"]
        add(name,seed,[v[0] for v in vals],[(a,d) for _,a,d in vals])
    parent_rows = []
    means = {name:{k:np.mean([v[k] for v in d],axis=0) for k in d[0]} for name,d in pilots.items()}
    assert all(len(pilots[k])==3 for k in VARIANTS)
    j = rms(truth[0]-ref[0][:,None])
    fixed = np.asarray(lock["fixed"])[(IDX//8)%4]
    for i in range(N):
        mask = IDX//8==i
        parent_rows.append(dict(parent=512+i,task=1+i%4,anchor_mrad=j[mask,0].mean(),
                           fixed_mrad=j[IDX,fixed][mask].mean(),oracle_mrad=j[mask].min(1).mean(),
                           **{name+"_"+k:means[name][k][i] for name in ("fork","static","transformer",
                              "naid","gru","G0","wide2","G4") for k in ("position","effect","regret")}))
    for name,control in means.items():
        for k,x in control.items():
            target = means["fork"][k]
            change = target-x
            lo,hi = interval(change)
            pairs.append(dict(baseline=name,metric=k,parents=N,seeds=len(pilots[name]),fork=target.mean(),
                        reference=x.mean(),change=change.mean(),lo=lo,hi=hi,
                        improvement=1-target.mean()/x.mean() if x.mean()>0 else "NA",
                        better=(change<-1e-8).sum(),worse=(change>1e-8).sum()))
    for label,rows in (("models",details),("risk",risk),("pairs",pairs),("parents",parent_rows)):
        table(f"train{steps}_"+label,rows)
    print("verified",len(details),len(risk),len(pairs),len(parent_rows),lock["fallback"])
    print("fixed",j[IDX,fixed].mean(),"default",j[:,0].mean(),"oracle",j.min(1).mean())
    for k in ("position","effect","regret"):
        print(k, sorted(((round(x[k].mean(),6),name) for name,x in means.items()))[:6],
              "fork",means["fork"][k].mean())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=["freeze","score"])
    cli.add_argument("--steps",type=int,choices=(2500,20000),required=True)
    args = cli.parse_args()
    (freeze if args.phase=="freeze" else score)(args.steps)
