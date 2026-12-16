"""P12N. Fixed network comparison, selection decomposition and transfer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from p11_family import ROOT,WORK,digest
from p11_fork import rms
from p11_train import RUN as PREV
from p11_dag import record,now,locked
from p12_learn import Router,VARIANTS,SEEDS,build,predictions,signature,RUN
from p12_gate import table
from p12_probe import CACHE,LAGS,arrays
from p12_identify import data

REGISTRY = ROOT/"results/p12_model_lock.json"
METRICS = ("position","effect","regret","tracking","p95_effect","wrong","mean_path_regret")


def models():
    lock = json.loads(REGISTRY.read_text())
    expected = signature()
    assert len(lock["models"])==36
    for item in lock["models"]:
        root = RUN/f"{item['model']}_{item['seed']}"
        receipt = json.loads((root/"train.done").read_text())
        assert receipt["exit"]==0 and receipt["step"]==2560
        assert all(receipt["config"][k]==v for k,v in expected.items())
        assert all(digest(root/k)==sha for k,sha in receipt["hashes"].items())
        assert receipt["config"]["sample"]==item["sample"]
        assert receipt["hashes"]["last.pt"]==item["last"]
        assert receipt["hashes"]["final.npz"]==item["prediction"]
        yield item["model"],item["seed"],root,receipt


def freeze():
    # Independent response generation in p12_identify; no labels load here.
    with locked(CACHE/"frozen"):
        sig = digest(REGISTRY)
        rows = []
        for lag in LAGS:
            raw,ref = arrays(lag)
            key = None
            for name,seed,root,receipt in models():
                p = CACHE/"frozen"/f"{lag}_{name}_{seed}.npz"
                tag = p.with_suffix(".done")
                inp = dict(code=digest(Path(__file__)),lock=sig,lag=lag,
                         inputs=[digest(CACHE/str(lag)/f"{i}.done") for i in range(1024,1536,32)],
                         weights=receipt["hashes"]["last.pt"])
                if tag.exists():
                    assert json.loads(tag.read_text())==dict(inp,sha=digest(p),exit=0)
                else:
                    if key!=name:
                        # The shared batch slicer expects a tensor in the training
                        # target slot. It is explicitly empty during inference.
                        d = build(raw,name)+(ref.new_empty(len(ref),0),ref)
                        key = name
                    net = Router(name).cuda()
                    state = torch.load(root/"last.pt",map_location="cpu",weights_only=True)
                    net.load_state_dict(state["model"])
                    y,j,w = predictions(net,d)
                    assert y.shape==(4096,7,200) and np.isfinite(y).all() and np.isfinite(j).all()
                    np.savez(p,y=y,j=j,w=w)
                    record(tag,dict(inp,sha=digest(p),exit=0))
                rows.append(dict(lag_ms=lag,model=name,seed=seed,weights=inp["weights"],predictions=digest(p)))
                record(CACHE/"frozen"/"heartbeat.json",dict(completed=len(rows),time=now()))
                if seed==5103:
                    print("frozen",lag,name,flush=True)
            del d,raw,ref
        assert len(rows)==108
        table("transfer_lock",rows)
        record(CACHE/"frozen"/"sealed.json",dict(lock=sig,rows=rows,exit=0))


def access(folder,k):
    with np.load(folder/("final.npz" if k=="final" else "preselected.npz")) as f:
        return f["y"].astype(float),f["j"].astype(float)


def measure(y,cost,j,ref,truth):
    err = y-truth
    effect = rms(err[:,1:]-err[:,:1]).mean(1)
    paths = rms(y-ref[:,None])
    i = np.arange(len(y))
    chosen = cost.argmin(1)
    track = j[i,chosen]
    regret = track-j.min(1)
    return dict(position=rms(err).mean(1),effect=effect,tracking=track,regret=regret,
             wrong=(regret>1.e-8).astype(float),mean_path_regret=j[i,paths.argmin(1)]-j.min(1))


def score(transfer):
    groups,summary,paired,learning = [],[],[],[]
    members = list(models())
    if transfer:
        stored = json.loads((CACHE/"frozen"/"sealed.json").read_text())
        assert stored["exit"]==0 and stored["lock"]==digest(REGISTRY)
        hashes = {(r["lag_ms"],r["model"],r["seed"]):r["predictions"] for r in stored["rows"]}
        fresh = [data(np.arange(i,i+32),True) for i in range(1024,1536,32)]
        raw = {k:np.concatenate([a[k] for a,_ in fresh]) for k in ("ref",)}
        labels = np.concatenate([y["y"] for _,y in fresh])
        del fresh
        contexts = [(lag,"final") for lag in LAGS]
    else:
        with np.load(WORK/"validation.npz") as f:
            raw,labels = dict(ref=f["ref"]),f["labels"]
        contexts = [(0,"final"),(0,"preselected")]
    n = len(labels)//8
    target = 1000*labels
    ref = 1000*raw["ref"]
    J = rms(target-ref[:,None])
    for lag,stage in contexts:
        all_records = {}
        for name,seed,root,receipt in members:
            if transfer:
                p = CACHE/"frozen"/f"{lag}_{name}_{seed}.npz"
                assert digest(p)==hashes[(lag,name,seed)]
                with np.load(p) as f:
                    y,cost = f["y"].astype(float),f["j"].astype(float)
            else:
                y,cost = access(root,stage)
                if stage=="final":
                    curve = json.loads((root/"curve.json").read_text())
                    assert len(curve)==20 and curve[-1]["step"]==2560
                    learning.extend(dict(model=name,seed=seed,parameters=receipt["parameters"],
                                    best_step=receipt["best_step"],**v) for v in curve)
            all_records.setdefault(name,[]).append(measure(y,cost,J,ref,target))
        if transfer:
            base = []
            for i in range(1024,1536,32):
                with np.load(CACHE/str(lag)/f"{i}.npz") as f:
                    base.append((f["base"],f["score"]))
            b,s = (np.concatenate(v).astype(float) for v in zip(*base))
        else:
            with np.load(WORK/"validation_physics.npz") as f:
                b,s = 1000*f["base"][:,:4].astype(float),f["score"][:,:4].astype(float)
            old = []
            for seed in SEEDS:
                root = PREV/f"fork_{seed}_20000"
                item = json.loads((root/"train.done").read_text())
                assert item["outputs"]["validation.npz"]==digest(root/"validation.npz")
                with np.load(root/"validation.npz") as z:
                    y = z["y"].astype(float)
                old.append(measure(y,rms(y-ref[:,None]),J,ref,target))
            all_records["P11_preselected"] = old
        for size in (1,4):
            w = 1/(1+10*s[:,:size])
            w /= w.sum(1,keepdims=True)
            y = (b[:,:size]*w[:,:,None,None]).sum(1)
            cost = (rms(b[:,:size]-ref[:,None,None])*w[:,:,None]).sum(1)
            all_records["G0" if size==1 else "cost4"] = [measure(y,cost,J,ref,target)]
        for task in (0,1,2,3,4):
            use = np.arange(n)%4==task-1 if task else np.ones(n,bool)
            ix = np.repeat(use,8)
            count = int(use.sum())
            means = {}
            for name,values in all_records.items():
                for k,item in enumerate(values):
                    summary.append(dict(stage=stage,lag_ms=lag,task=task,model=name,seed=SEEDS[k] if len(values)>1 else 0,
                          parents=count,histories=ix.sum(),**{m:a[ix].mean() for m,a in item.items()},
                          p95_effect=np.quantile(item["effect"][ix],.95),p99_regret=np.quantile(item["regret"][ix],.99)))
                means[name] = {m:np.mean([d[m][ix].reshape(count,8).mean(1) for d in values],0)
                               for m in values[0]}
            draws = np.random.default_rng(111217).integers(0,count,size=(10000,count))
            freq = np.bincount((draws+count*np.arange(10000)[:,None]).ravel(),minlength=draws.size).reshape(draws.shape)/count
            for name,values in means.items():
                delta = np.stack([means["aligned"][m]-a for m,a in values.items()],1)
                intervals = np.quantile(freq@delta,[.025,.975],axis=0)
                for i,(metric,x) in enumerate(values.items()):
                    paired.append(dict(stage=stage,lag_ms=lag,task=task,baseline=name,parents=count,metric=metric,
                         aligned=means["aligned"][metric].mean(),reference=x.mean(),change=delta[:,i].mean(),
                         lo=intervals[0,i],hi=intervals[1,i],improved=(delta[:,i]<-1e-8).sum(),
                         worsened=(delta[:,i]>1e-8).sum()))
            if not task:
                for i in range(n):
                    groups.append(dict(stage=stage,lag_ms=lag,parent=(1024 if transfer else 512)+i,task=i%4+1,
                             **{name+"_"+k:v[i] for name,q in means.items() for k,v in q.items()
                                if k in ("position","effect","regret","mean_path_regret")}))
                for name in ("aligned","plain","old_prior","permuted","gru","static","cost4","G0"):
                    print(lag,stage,name,*(round(means[name][k].mean(),5) for k in ("position","effect","regret","mean_path_regret")),flush=True)
    prefix = "transfer" if transfer else "neural"
    table(prefix+"_summary",summary)
    table(prefix+"_pairs",paired)
    table(prefix+"_parents",groups)
    if not transfer:
        table("neural_learning",learning)


if __name__=="__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["validation","freeze","transfer"])
    args = p.parse_args()
    if args.mode=="freeze":
        freeze()
    else:
        score(args.mode=="transfer")
