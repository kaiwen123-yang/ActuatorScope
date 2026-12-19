"""Independent parent resampling for the additional pre-fixed development root."""
import argparse
from pathlib import Path
import json
import numpy as np
from p15_tables import OUT,hash_file,intervals,table

FOLDER=OUT.parent/"local/p15/feedback_replica"
DEST=OUT/"p15_replica_stats.npz"
REC=OUT/"p15_replica_receipt.json"


def extract():
    path=FOLDER/"protocol.json"
    cfg=json.loads(path.read_text())
    rows=[]
    for shard in range(8):
        assert json.loads((FOLDER/f"worker_{shard}/final.done").read_text())==dict(
               config=cfg,exit=0,shard=shard)
    for i in range(0,1024,32):
        f=FOLDER/f"run_{i:04d}.npz"
        assert json.loads(f.with_suffix(".done").read_text())==dict(
               config=cfg,part=i,exit=0,sha=hash_file(f))
        with np.load(f,allow_pickle=False) as z:
            y=z["y"]
            rms=np.sqrt(((y-z["ref"][:,None])**2).mean(-1))*1000
            rows.append((rms,z["actions"],z["pairs"],z["local_gn"],z["nodes"]))
    a,b,c,d,e=map(np.concatenate,zip(*rows))
    np.savez_compressed(DEST,cost=a,action=b,pair=c,gn=d,nodes=e)
    REC.write_text(json.dumps(dict(config=cfg,protocol=hash_file(path),sha=hash_file(DEST)),
                   indent=2,sort_keys=True)+"\n",newline="\n")


def score(write):
    meta=json.loads(REC.read_text())
    assert meta["sha"]==hash_file(DEST)
    assert meta["protocol"]=="6285162741be5dcb26270b66be4eee5c46f22f6d9204642000f2681f563701ce"
    cfg=meta["config"]
    assert cfg["weights"]==hash_file(OUT/"p15_depth_receipt.json")
    assert cfg["driver"]==hash_file(Path(__file__).with_name("p15_replica.py"))
    assert cfg["input"]==hash_file(Path(__file__).with_name("p15_roll.py"))
    assert (cfg["root"],cfg["parents"],cfg["cut"])==(15121911,128,200)
    assert not cfg["hardware"] and not cfg["timed"]
    names=cfg["methods"]
    assert names[:2]==["gn4","signed"] and len(set(names))==20
    with np.load(DEST,allow_pickle=False) as f:
        r,a,plans,g,nodes=[f[k] for k in ("cost","action","pair","gn","nodes")]
    assert r.shape==(1024,20) and np.isfinite(r).all()
    assert nodes.shape==(384,) and (nodes[::12]==32).all()
    assert a.shape==plans.shape==g.shape==(1024,20,12)
    np.testing.assert_array_equal(a,plans//7)
    np.testing.assert_array_equal(a[:,0],g[:,0])
    assert a.min()>=0 and a.max()<7
    runs=[];rows=[];pairs=[];by_parent=[]
    groups={"gn4":[0],"signed":[1]}
    for j,k in enumerate(names[2:],2):
        same=(a[:,j]==a[:,0]).all(1)
        np.testing.assert_array_equal(r[same,j],r[same,0])
        groups.setdefault(k.rsplit("_",1)[0],[]).append(j)
        runs.append(dict(key=k,parents=128,segments=1024,tracking=r[:,j].mean(),
                     minus_gn=(r[:,j]-r[:,0]).mean(),same_actions=int(same.sum())))
    for k,ids in list(groups.items())[2:]:
        assert [int(names[j].rsplit("_",1)[1]) for j in ids]==[5101,5102,5103]
    comp=[(k,"gn4") for k in list(groups)[1:]]
    for size in ("1440k","14400k"):
        stem="eight_"+size+"_"
        comp.extend((stem+"fork",x) for x in (stem+"plain",stem+"gru","signed"))
    comp.append(("eight_14400k_fork","eight_1440k_fork"))
    for task in range(5):
        ix=np.arange(1024)
        if task: ix=ix[(ix//8)%4==task-1]
        n=len(ix)//8
        parent={}
        for k,ids in groups.items():
            v=r[ix][:,ids]
            u=v.mean(1)
            h=v-r[ix,:1]
            top=int(np.ceil(n*.05))
            parent[k]=u.reshape(n,8).mean(1)
            rows.append(dict(task=task,model=k,parents=n,segments=len(ix),seeds=len(ids),tracking=u.mean(),
                    worst5=np.sort(parent[k])[-top:].mean(),peak=u.max(),worst_harm=h.max(),
                    changes=int((a[ix][:,ids]!=g[ix][:,ids]).sum()),over1=int((h>1.).sum()),
                    better1=int((h< -1.).sum()),over5=int((h>5.).sum())))
        if not task:
            for i in range(n):
                by_parent.append(dict(parent=i,task=1+i%4,**{k:v[i] for k,v in parent.items()}))
        d=np.stack([parent[x]-parent[y] for x,y in comp],1)
        ci=intervals(d)
        for j,(x,y) in enumerate(comp):
            diff=d[:,j]
            loo=(diff.sum()-diff)/(n-1)
            pairs.append(dict(task=task,model=x,control=y,parents=n,mean=diff.mean(),
                        low=ci[0,j],high=ci[1,j],better=int((diff< -1.e-8).sum()),worse=int((diff>1.e-8).sum()),
                        loo_min=loo.min(),loo_max=loo.max()))
    for key,items in (("runs",runs),("summary",rows),("pairs",pairs),("parents",by_parent)):
        table("replica_"+key,items,write)
    print("PASS 20,480 episodes, 245,760 decisions, shared node count",nodes.sum())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract: extract()
    score(a.extract)
