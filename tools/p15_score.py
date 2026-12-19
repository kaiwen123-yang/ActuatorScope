"""Reconstruct reported choices, all summary statistics and parent-paired intervals on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT,hash_file,intervals,table

ROOT=OUT.parent
WORK=ROOT/"local/p15"
SIZES=("100k","450k","1440k","4800k","14400k")
METRICS=("position","effect","regret","state","param","energy","current")
PANELS={"pilot":128,"dev":128,"repeat":256,"shift":128}
PHYS=["gn4","signed","first","seven"]


def extract(panel):
    # Training and evaluation directories are not needed for the audit path.
    import p15_eval as evaluation
    import p15_collection as collection
    pilot=panel=="pilot"
    split="dev" if pilot else panel
    folder=WORK/"scores"/split
    specs=collection.members()
    wanted={k:v for k,v in specs.items() if not pilot or k.startswith("base_")}
    labels=PHYS+list(wanted)
    assert len(labels)==(73 if pilot else 136)
    scores=[];indices=[];models={}
    for key in labels:
        path=folder/f"{key}.npz"
        done=json.loads(path.with_suffix(".done").read_text())
        assert done["exit"]==0 and done["panel"]==split and done["name"]==key
        assert done["output"]==hash_file(path) and done["code"]==hash_file(ROOT/"tools/p15_eval.py")
        if key in wanted:
            m=json.loads((wanted[key]/"train.done").read_text())
            assert done["checkpoint"]==m["checkpoint"] and m["exit"]==0
            models[key]=m
        with np.load(path,allow_pickle=False) as data:
            if key=="gn4":
                actual=data["actual"]
            scores.append(data["values"].reshape(PANELS[panel],8,-1).mean(1))
            indices.append(data["pick"])
    dest=OUT/f"p15_{panel}_stats.npz"
    np.savez_compressed(dest,labels=labels,values=np.asarray(scores),picks=np.stack(indices),
                        fields=evaluation.FIELDS,actual=actual)
    receipt=dict(panel=panel,sha=hash_file(dest),hardware=False,
           weights={k:m["checkpoint"] for k,m in models.items()})
    if pilot:
        receipt["models"]=models
    else:
        receipt["lock"]=hash_file(WORK/"evaluation.lock")
    dest.with_suffix(".json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",newline="\n")


def validate(panel):
    path=OUT/f"p15_{panel}_stats.npz"
    receipt=json.loads(path.with_suffix(".json").read_text())
    assert receipt["sha"]==hash_file(path) and receipt["panel"]==panel and not receipt["hardware"]
    if panel=="pilot":
        models=receipt["models"]
    else:
        locked=OUT/"p15_model_receipt.json"
        assert receipt["lock"]==hash_file(locked)
        models=json.loads(locked.read_text())["models"]
    with np.load(path,allow_pickle=False) as z:
        labels,fields=z["labels"].tolist(),z["fields"].tolist()
        values,picks,actual=z["values"],z["picks"],z["actual"]
    n=PANELS[panel]
    total=len(labels)
    assert n==values.shape[1] and total==(73 if panel=="pilot" else 136)
    assert labels[:4]==PHYS and set(labels[4:])==set(models)
    assert len(labels)==len(set(labels)) and len(fields)==values.shape[2]==30
    assert picks.shape==(total,n*8) and actual.shape==(n*8,49) and picks.max()<49
    assert np.isfinite(values).all() and np.isfinite(actual).all()
    assert np.all(picks[3]%8==0)
    costs=actual[np.arange(n*8)[None],picks]
    regret=costs-actual.min(1)[None]
    for key,items in (("regret",regret),("cost",costs)):
        np.testing.assert_allclose(values[:,:,fields.index(key)],items.reshape(total,n,8).mean(2),
                                   atol=1.e-8,rtol=1.e-9)
    np.testing.assert_array_equal(values[3,:,:2],values[0,:,:2])
    for name in ("delay","servo","aw","inside","coverage","all_miss","agree_miss"):
        v=values[:,:,fields.index(name)]
        assert np.all((v>=0)&(v<=1.000001))
    assert np.all(values[:,:,fields.index("agree_miss")]<=values[:,:,fields.index("all_miss")])
    groups={k:[i] for i,k in enumerate(PHYS)}
    schedules={}
    for j,key in enumerate(labels[4:],4):
        model=models[key];c=model["config"]
        group,seed=key.rsplit("_",1)
        version,size,method=group.split("_",2)
        assert (c["kind"],c["size"],str(c["seed"]))==(method,size,seed)
        assert c["steps"]==(1024 if version=="base" else 2048)
        assert c["batch"]==32 and c["branches"]==8 and not c["device_io"]
        schedule=(version,c["seed"])
        assert schedules.setdefault(schedule,c["sampling"])==c["sampling"]
        assert model["exit"]==0 and model["checkpoint"]==receipt["weights"][key]
        assert [p["step"] for p in model["trace"]]==list(range(128,c["steps"]+1,128))
        assert all(np.isfinite(v["loss"]+v["gradient"]) for v in model["trace"])
        assert abs(model["parameters"]/(int(size[:-1])*1000)-1)<.05
        groups.setdefault(group,[]).append(j)
    for group,ids in groups.items():
        if group not in PHYS:
            assert {models[labels[j]]["config"]["seed"] for j in ids}=={5101,5102,5103}
    return labels,fields,values,picks,regret,groups,models


def contrasts(groups):
    results=[]
    def add(name,others):
        for b in others:
            if name in groups and b in groups and name!=b and (name,b) not in results:
                results.append((name,b))
    for v in ("base","long","more","tuned"):
        for size in SIZES:
            k=f"{v}_{size}_"
            focus=k+("robust" if v=="tuned" else "fork")
            add(focus,["gn4","signed",k+"plain",k+"gru"])
            if size!="1440k":
                add(focus,[v+"_1440k_"+("robust" if v=="tuned" else "fork")])
            if size=="1440k":
                add(focus,[s for s in groups if s.startswith(k)])
            for kind in ("fork","plain","gru"):
                if v=="long": add(k+kind,[f"base_{size}_{kind}"])
                if v=="more": add(k+kind,[f"long_{size}_{kind}"])
                if v=="tuned": add(k+("robust" if kind=="fork" else kind),[f"long_{size}_{kind}"])
    add("signed",["gn4"])
    add("gn4",["first","seven"])
    return results


def evaluate(panel,write=False):
    labels,fields,s,pick,reg,groups,models=validate(panel)
    n=PANELS[panel]
    rows=[];seeds=[];pairs=[];strata=[]
    groupmean={name:s[ii].mean(0) for name,ii in groups.items()}
    grouped_reg={name:reg[ii].mean(0) for name,ii in groups.items()}
    for j,key in enumerate(labels[4:],4):
        run=models[key]
        seeds.append(dict(name=key,parameters=run["parameters"],steps=run["config"]["steps"],
                  training_seconds=run["trace"][-1]["seconds"],peak_MiB=max(k["MiB"] for k in run["trace"]),
                  **dict(zip(fields,s[j].mean(0)))))
    comparisons=contrasts(groups)
    for task in range(5):
        idx=np.arange(n) if task==0 else np.arange(task-1,n,4)
        ix=(8*idx[:,None]+np.arange(8)).ravel()
        for name,ids in groups.items():
            per=groupmean[name][idx].mean(0)
            r=grouped_reg[name][ix]
            d=reg[ids][:,ix]-reg[0,ix]
            top=int(np.ceil(len(ix)*.01))
            rows.append(dict(task=task,model=name,parents=len(idx),segments=len(ix),seeds=len(ids),
                  params=models[labels[ids[0]]]["parameters"] if name not in PHYS else "NA",
                  **dict(zip(fields,per)),worst1=np.sort(r)[-top:].mean(),worst=r.max(),top=top,
                  above5=int((reg[ids][:,ix]>5).sum()),improved=int((d< -1.e-8).sum()),
                  harmed=int((d>1.e-8).sum()),harm1=int((d>1).sum()),
                  switches=int((pick[ids][:,ix]!=pick[0,ix]).sum())))
        metrics=METRICS if not task else ("position","effect","regret")
        keep=comparisons if not task else [(a,b) for a,b in comparisons if b in ("gn4","signed") or
                      (a.startswith(("base_1440k_fork","tuned_1440k_robust")) and b.endswith(("plain","gru")))]
        delta=np.stack([(groupmean[a]-groupmean[b])[idx][:,[fields.index(m) for m in metrics]]
                        for a,b in keep],axis=1)
        ci=intervals(delta)
        for j,(a,b) in enumerate(keep):
            for l,metric in enumerate(metrics):
                z=delta[:,j,l]
                loo=(z.sum()-z)/(len(z)-1)
                pairs.append(dict(task=task,model=a,control=b,metric=metric,parents=len(idx),
                        mean=z.mean(),low=ci[0,j,l],high=ci[1,j,l],loo_min=loo.min(),loo_max=loo.max(),
                        improved=int((z< -1.e-8).sum()),worse=int((z>1.e-8).sum())))
    # Diagnostic subsets defined by baseline mistakes, never inputs to the model.
    for tag,mask in (("GN_optimal",reg[0]<=1.e-8),("GN_between", (reg[0]>1.e-8)&(reg[0]<=5)),
                     ("GN_over5",reg[0]>5)):
        if not mask.any():
            continue
        for name,ids in groups.items():
            delta=reg[ids][:,mask]-reg[0,mask]
            strata.append(dict(subset=tag,model=name,parents=int(mask.reshape(-1,8).any(1).sum()),
                    segments=int(mask.sum()),seeds=len(ids),regret=reg[ids][:,mask].mean(),
                    contribution=delta.sum()/len(ids)/(n*8),harm1=int((delta>1).sum())))
    for key,out in (("summary",rows),("pairs",pairs),("runs",seeds),("errors",strata)):
        table(panel+"_"+key,out,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=PANELS)
    p.add_argument("--extract",action="store_true")
    a=p.parse_args()
    if a.extract: extract(a.panel)
    evaluate(a.panel,a.extract)
