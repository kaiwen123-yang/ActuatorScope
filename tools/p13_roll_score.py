"""Release action/time statistics and recompute all paired closed-loop comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
from p13_net_score import OUT,table,hash_file,intervals

WORK=OUT.parent/"local/p13/neural"
PATH=OUT/"p13_roll_stats.npz"


def collect():
    result={}
    configs={}
    for panel in ("V","H","HM"):
        dirs=([WORK/"rolling"/panel] if panel!="HM" else
              [WORK/"menu/rolling"/f"shard_{i}" for i in range(4)])
        chunks=[]
        for folder in dirs:
            final=json.loads((folder/"final.done").read_text())
            assert final["exit"]==0 and not final["config"]["hardware"]
            assert final["config"]["seed"]==5101
            configs.setdefault(panel,[]).append(final["config"])
            for path in sorted(folder.glob("part_*.npz")):
                offset=len(chunks)*32
                marker=json.loads(path.with_suffix(".done").read_text())
                assert marker==dict(config=final["config"],begin=offset,output=hash_file(path),exit=0)
                with np.load(path,allow_pickle=False) as z:
                    rms=1000*np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))
                    np.testing.assert_array_equal(rms,z["rms"])
                    chunks.append((z["actions"],z["late"],rms))
        assert len(chunks)==32
        names=configs[panel][0]["methods"]
        assert all(c["methods"]==names for c in configs[panel])
        result[panel+"_names"]=names
        for key,items in zip(("actions","late","rms"),zip(*chunks)):
            result[panel+"_"+key]=np.concatenate(items)
    np.savez_compressed(PATH,**result)
    (OUT/"p13_roll_receipt.json").write_text(json.dumps({"sha":hash_file(PATH),"config":configs},
            sort_keys=True,indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads((OUT/"p13_roll_receipt.json").read_text())
    assert meta["sha"]==hash_file(PATH)
    stats,pairs=[],[]
    for panel in ("V","H","HM"):
        with np.load(PATH,allow_pickle=False) as data:
            names,a,late,rms=[data[panel+"_"+key] for key in ("names","actions","late","rms")]
        names=names.tolist()
        assert names[:3]==["gn","signed","consensus"]
        assert rms.shape==(1024,len(names)) and a.shape==(*rms.shape,12)
        assert late.shape==(*a.shape,2) and (late>=0).all() and (late[:,3:,:,-1]>0).all()
        assert a.min()>=0 and a.max()<49 and np.isfinite(rms).all()
        source="mismatch" if panel=="HM" else "net"
        prefix=panel[0]
        with np.load(OUT/f"p13_{source}_stats.npz",allow_pickle=False) as data:
            labels=data["labels"].tolist()
            picks=data[prefix+"_pick"][:1024]
            actual=data[prefix+"_actual"][:1024]
        for task in range(5):
            idx=np.arange(len(a))
            if task:
                idx=idx[(idx//8)%4==task-1]
            n=len(idx)//8
            for j,name in enumerate(names):
                same=(a[idx,j]//7==a[idx,0]//7).all(1)
                np.testing.assert_array_equal(rms[idx[same],j],rms[idx[same],0])
                top=int(np.ceil(n*.05))
                net=j>=3
                u=late[idx,j].sum(-1)
                total=u.size
                first=a[idx,j,0]
                if j!=2:
                    previous=picks[idx,labels.index(name+("_5101" if net else ""))]
                    diff=abs(actual[idx,first]-actual[idx,previous])
                    distinct=int((previous!=first).sum())
                    largest=diff.max()
                else:
                    distinct,largest="NA","NA"
                stats.append(dict(panel=panel,task=task,model=name,parents=n,segments=len(idx),
                    tracking=rms[idx,j].mean(),worst5=np.sort(rms[idx,j].reshape(n,8).mean(1))[-top:].mean(),
                    same_actions_as_gn=int(same.sum()),first_id_diff=distinct,max_first_cost_diff=largest,
                    timing_count=total if net else "NA",under_1ms=int((u<=1.e6).sum()) if net else "NA",
                    extra_median_ms=float(np.median(late[idx,j,:,1]))/1.e6 if net else "NA",
                    extra_p99_ms=np.quantile(late[idx,j,:,1],.99)/1.e6 if net else "NA"))
            contrasts=[(j,0) for j in range(1,len(names))]+[(3,j) for j in range(1,len(names)) if j!=3]
            parent=rms[idx].reshape(n,8,len(names)).mean(1)
            d=np.stack([parent[:,j]-parent[:,k] for j,k in contrasts],1)
            ci=intervals(d)
            for col,(j,k) in enumerate(contrasts):
                z=d[:,col]
                loo=(z.sum()-z)/(n-1)
                pairs.append(dict(panel=panel,task=task,model=names[j],comparison=names[k],parents=n,
                    mean=z.mean(),low=ci[0,col],high=ci[1,col],loo_min=loo.min(),loo_max=loo.max(),
                    better=int((z< -1e-8).sum()),worse=int((z>1e-8).sum())))
    table("roll_summary",stats,write)
    table("roll_pairs",pairs,write)
    # Cross-check independently measured nominal feedback in C and CM.
    import csv
    for panel,suffix in (("V",""),("HM","menu_")):
        with (OUT/("p13_control_"+suffix+"summary.csv")).open() as f:
            rows=list(csv.DictReader(f))
        for model,ref in (("gn","GN4_49"),("signed","signed4_49")):
            for task in range(5):
                own=next(v for v in stats if v["task"]==task and v["model"]==model and v["panel"]==panel)
                old=next(v for v in rows if v["profile"]=="ideal" and v["panel"]==("M" if suffix else "V")
                        and v["method"]==ref and int(v["cut"])==200 and int(v["task"])==task)
                assert abs(own["tracking"]-float(old["tracking"]))<1.e-7
    print("PASS C and CM, both anchors, both panels and all tasks")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    args=cli.parse_args()
    if args.extract:
        collect()
    score(args.extract)
