"""CPU-only paired audit of unpaced rolling execution using released decisions and RMS."""
import argparse
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT,table,hash_file,intervals

WORK=OUT.parent/"local/p15"
DEST=OUT/"p15_feedback_stats.npz"
RECEIPT=OUT/"p15_feedback_receipt.json"


def extract():
    folder=WORK/"rolling"
    marker=json.loads((folder/"plant.done").read_text())
    cfg=marker["config"]
    assert marker["sha"]==hash_file(folder/"plant.npz")
    chunks=[]
    for shard in range(4):
        assert json.loads((folder/f"worker_{shard}/final.done").read_text())==dict(config=cfg,shard=shard,exit=0)
    for i in range(0,256,32):
        path=folder/f"batch_{i:04d}.npz"
        assert json.loads(path.with_suffix(".done").read_text())==dict(
                config=cfg,sha=hash_file(path),begin=i,exit=0)
        with np.load(path,allow_pickle=False) as z:
            rms=np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))*1000
            chunks.append((rms,z["actions"],z["pairs"],z["local_gn"],z["nodes"]))
    r,a,pair,gn,counts=map(np.concatenate,zip(*chunks))
    np.savez_compressed(DEST,rms=r,action=a,pair=pair,local_gn=gn,prefixes=counts)
    RECEIPT.write_text(json.dumps(dict(sha=hash_file(DEST),config=cfg),indent=2,sort_keys=True)+"\n",newline="\n")


def score(write):
    meta=json.loads(RECEIPT.read_text())
    c=meta["config"]
    assert meta["sha"]==hash_file(DEST) and c["plan"]==hash_file(OUT/"p15_model_receipt.json")
    names=c["models"]
    assert c["parents"]==32 and c["seed"]==5101 and c["root"]==15121903
    assert not c["hardware"] and not c["timed"] and names[:2]==["gn4","signed"]
    assert len(names)==len(set(names))==26
    with np.load(DEST,allow_pickle=False) as z:
        rms,act,pairs,local,prefix=[z[k] for k in ("rms","action","pair","local_gn","prefixes")]
    assert rms.shape==(256,26) and np.isfinite(rms).all() and act.shape==(256,26,12)
    np.testing.assert_array_equal(act,pairs//7)
    assert act.min()>=0 and act.max()<=6 and prefix.shape==(96,)
    assert np.all(prefix[::12]==32) and (np.diff(prefix.reshape(-1,12),axis=1)>=0).all()
    np.testing.assert_array_equal(act[:,0],local[:,0])
    with np.load(OUT/"p15_repeat_stats.npz",allow_pickle=False) as x:
        labels=x["labels"].tolist()
        old=x["picks"][[labels.index(k) for k in names],:256].T
        cost=x["actual"][:256]
    # Batch dimensions of the two implementations differ. Preserve
    # differences in near-tied indices and their true once-only cost.
    ix=np.arange(256)
    ref=cost[ix,old[:,0]]
    first=np.stack([cost[ix,pairs[:,j,0]] for j in range(26)],1)
    names=[k.replace("_5101","") for k in names]
    comp=[(j,0) for j in range(1,len(names))]
    for j in range(2,len(names),3):
        comp.extend([(j,j+1),(j,j+2),(j,1)])
        if "14400k" in names[j]:
            comp.append((j,j-3))
        if names[j].startswith("tuned"):
            comp.append((j,j-12))
    rows=[];comparisons=[];slices=[]
    for task in range(5):
        idx=ix if not task else ix[ix//8%4==task-1]
        n=len(idx)//8
        for j,key in enumerate(names):
            same=(act[idx,j]==act[idx,0]).all(1)
            assert (rms[idx[same],j]==rms[idx[same],0]).all()
            moves=pairs[idx,j,0]!=old[idx,j]
            change=rms[idx,j]-rms[idx,0]
            stats=first[idx,j]-cost[idx,old[idx,j]]
            high=int(np.ceil(.05*n))
            rows.append(dict(task=task,model=key,parents=n,histories=len(idx),
                 tracking=rms[idx,j].mean(),worst5=np.sort(rms[idx,j].reshape(-1,8).mean(1))[-high:].mean(),
                 peak=rms[idx,j].max(),over1=int((change>1.).sum()),below1=int((change< -1.).sum()),
                 first_id_diff=int(moves.sum()),first_abs_max=abs(stats).max(),
                 same_path=int(same.sum()),local_changes=int((act[idx,j]!=local[idx,j]).sum()),
                 first_once_cost=first[idx,j].mean(),first_once_delta=(first[idx,j]-ref[idx]).mean()))
        for label,values in (("tracking",rms),("once",first)):
            d=values[idx].reshape(n,8,-1).mean(1)
            diff=np.stack([d[:,a]-d[:,b] for a,b in comp],1)
            ci=intervals(diff)
            for j,(a,b) in enumerate(comp):
                x=diff[:,j]
                loo=(x.sum()-x)/(n-1)
                comparisons.append(dict(task=task,metric=label,method=names[a],control=names[b],parents=n,
                      mean=x.mean(),low=ci[0,j],high=ci[1,j],better=int((x< -1.e-8).sum()),
                      worse=int((x>1.e-8).sum()),loo_min=loo.min(),loo_max=loo.max()))
    for j,key in enumerate(names):
        for t in range(12):
            slices.append(dict(model=key,tick=t,histories=256,local_changes=int((act[:,j,t]!=local[:,j,t]).sum()),
                  different_from_reference=int((act[:,j,t]!=act[:,0,t]).sum()),
                  changed_prefix=int((act[:,j,:t+1]!=act[:,0,:t+1]).any(1).sum())))
    table("feedback_summary",rows,write)
    table("feedback_pairs",comparisons,write)
    table("feedback_steps",slices,write)
    print("PASS 26 controllers, 6656 episodes, 79872 decisions,",int(prefix.sum()),"shared prefixes")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
