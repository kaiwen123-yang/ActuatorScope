"""Public NumPy check of paired depth ablations and two/four/eight passes."""
import argparse
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT,table,hash_file,intervals

LOCK=OUT/"p15_depth_receipt.json"


def score(write=False):
    rule=json.loads(LOCK.read_text())
    old=OUT/"p15_model_receipt.json"
    assert rule["base"]==hash_file(old) and not rule["hardware"]
    base=json.loads(old.read_text())["models"]
    batches={}
    for k,m in rule["models"].items():
        assert m["config"]["origin"]==base["more_"+k]["checkpoint"]
        assert [s["step"] for s in m["trace"]]==list(range(128,8193,128))
        assert m["trace"][:16]==base["more_"+k]["trace"]
        assert m["config"]["driver"]==rule["source"]["p15_depth.py"]
        seed=m["config"]["seed"]
        assert batches.setdefault(seed,m["config"]["sampling"])==m["config"]["sampling"]
    assert len(rule["models"])==18
    assert len(rule["coupled"])==18
    for key,m in rule["coupled"].items():
        assert m["config"]["sampling"]==base["base_"+key]["config"]["sampling"]
        assert m["config"]["steps"]==1024 and m["exit"]==0
    rows=[];pairs=[];seeds=[]
    for panel,n,root in (("repeat",256,15121906),("shift",128,15121907)):
        assert rule["panels"][panel]==[root,n]
        file=OUT/f"p15_depth_{panel}.npz"
        receipt=json.loads(file.with_suffix(".json").read_text())
        assert receipt==dict(panel=panel,exit=0,lock=hash_file(LOCK),sha=hash_file(file))
        with np.load(file,allow_pickle=False) as data:
            v,a,y=[data[k] for k in ("values","chosen","actual")]
            labels,fields=data["labels"].tolist(),data["fields"].tolist()
        assert v.shape==(106,n,30) and a.shape==(106,n*8) and y.shape==(n*8,49)
        assert np.isfinite(v).all() and a.max()<49
        reg=y[np.arange(n*8)[None],a]-y.min(1)[None]
        np.testing.assert_allclose(reg.reshape(106,n,8).mean(2),v[:,:,fields.index("regret")],atol=1.e-8,rtol=0)
        groups={k:[i] for i,k in enumerate(labels[:4])}
        for i,key in enumerate(labels[4:],4):
            e,s,k,seed=key.split("_")
            assert f"{s}_{k}_{seed}" in rule["models"]
            groups.setdefault(key.rsplit("_",1)[0],[]).append(i)
            seeds.append(dict(panel=panel,name=key,**dict(zip(fields,v[i].mean(0)))))
        assert len(groups)==38 and all(len(g)==3 for g in list(groups.values())[4:])
        for task in range(5):
            idx=np.arange(n) if task==0 else np.arange(task-1,n,4)
            ix=(idx[:,None]*8+np.arange(8)).ravel()
            summary={}
            for name,ids in groups.items():
                r=reg[ids][:,ix].mean(0)
                h=int(np.ceil(len(ix)*.01))
                summary[name]=v[ids][:,idx].mean(0)
                rows.append(dict(panel=panel,task=task,name=name,parents=len(idx),segments=len(ix),
                      worst1=np.sort(r)[-h:].mean(),maximum=r.max(),**dict(zip(fields,summary[name].mean(0)))))
            comps=[]
            for size in ("1440k","14400k"):
                for k in ("fork","plain","gru"):
                    m=size+"_"+k
                    comps.extend([("eight_"+m,"two_"+m),("eight_"+m,"four_"+m),("four_"+m,"two_"+m)])
                for k in ("two","four","eight"):
                    name=k+"_"+size+"_fork"
                    comps.extend([(name,k+"_"+size+"_plain"),(name,k+"_"+size+"_gru"),(name,"gn4")])
            for k in ("two","four","eight"):
                comps.append((k+"_14400k_fork",k+"_1440k_fork"))
            for size in ("1440k","14400k"):
                prefix="coupled_"+size+"_"
                key=prefix+"fork"
                for method in ("fork","plain","gru"):
                    comps.append((prefix+method,"base_"+size+"_"+method))
                comps.extend([(key,"gn4"),(key,prefix+"plain"),(key,prefix+"gru"),
                              ("prior_"+size+"_fork",key),("noroute_"+size+"_fork",key)])
            measures=("position","effect","regret","energy","state") if not task else ("effect","regret")
            columns=[fields.index(s) for s in measures]
            diff=np.stack([(summary[l]-summary[r])[:,columns] for l,r in comps],axis=1)
            ci=intervals(diff)
            for j,(left,right) in enumerate(comps):
                for k,metric in enumerate(measures):
                    delta=diff[:,j,k]
                    loo=(delta.sum()-delta)/(len(delta)-1)
                    pairs.append(dict(panel=panel,task=task,method=left,control=right,metric=metric,parents=len(idx),
                        mean=delta.mean(),low=ci[0,j,k],high=ci[1,j,k],better=int((delta< -1.e-8).sum()),
                        worse=int((delta>1.e-8).sum()),loo_min=loo.min(),loo_max=loo.max()))
    table("depth_summary",rows,write)
    table("depth_pairs",pairs,write)
    table("depth_runs",seeds,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    score(cli.parse_args().write)
