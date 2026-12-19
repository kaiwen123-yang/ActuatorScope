"""Additional exploratory 64-parent, three-seed sequential feedback audit."""
import argparse
import json
import numpy as np
from p15_tables import OUT,hash_file,intervals,table

WORK=OUT.parent/"local/p15/feedback_three"
DEST=OUT/"p15_three_stats.npz"
RECEIPT=OUT/"p15_three_receipt.json"


def extract():
    cfg=json.loads((WORK/"protocol.json").read_text())
    for shard in range(4):
        path=WORK/f"worker_{shard}"/"final.done"
        assert json.loads(path.read_text())==dict(config=cfg,shard=shard,exit=0)
    all_data=[]
    for first in range(0,512,32):
        path=WORK/f"batch_{first:04d}.npz"
        assert json.loads(path.with_suffix(".done").read_text())==dict(
           config=cfg,begin=first,sha=hash_file(path),exit=0)
        with np.load(path,allow_pickle=False) as z:
            cost=np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))*1000
            all_data.append((cost,z["actions"],z["pairs"],z["local_gn"],z["nodes"]))
    c,a,p,g,nodes=map(np.concatenate,zip(*all_data))
    np.savez_compressed(DEST,rms=c,decision=a,pair=p,local=g,nodes=nodes)
    RECEIPT.write_text(json.dumps(dict(config=cfg,sha=hash_file(DEST),
              protocol=hash_file(WORK/"protocol.json")),indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads(RECEIPT.read_text())
    c=meta["config"]
    assert meta["sha"]==hash_file(DEST)
    assert meta["protocol"]=="4749f035afde7a7e936b36571bba63360cf5aea36466e5f4822dacd5c536c98b"
    assert c["plan"]==hash_file(OUT/"p15_model_receipt.json") and not c["hardware"] and not c["timed"]
    assert c["seed"]==[5101,5102,5103] and c["root"]==15121908 and c["parents"]==64
    labels=c["models"]
    assert len(labels)==len(set(labels))==41 and labels[:2]==["gn4","signed"]
    trained=json.loads((OUT/"p15_model_receipt.json").read_text())["models"]
    with np.load(DEST,allow_pickle=False) as z:
        rms,a,p,g,nodes=[z[k] for k in ("rms","decision","pair","local","nodes")]
    assert rms.shape==(512,41) and a.shape==g.shape==(512,41,12)
    assert np.isfinite(rms).all() and np.all((a>=0)&(a<7))
    assert nodes.shape==(192,) and (nodes[::12]==32).all()
    np.testing.assert_array_equal(a,p//7)
    np.testing.assert_array_equal(a[:,0],g[:,0])
    groups={"gn4":[0],"signed":[1]}
    seeds=[]
    for j,name in enumerate(labels[2:],2):
        assert name in trained
        subset=(a[:,j]==a[:,0]).all(1)
        np.testing.assert_array_equal(rms[subset,j],rms[subset,0])
        group=name.rsplit("_",1)[0]
        groups.setdefault(group,[]).append(j)
        seeds.append(dict(method=name,parents=64,segments=512,tracking=rms[:,j].mean(),
                 delta=(rms[:,j]-rms[:,0]).mean(),same_actions=int(subset.sum()),
                 changed=int((a[:,j]!=g[:,j]).sum()),peak=rms[:,j].max()))
    for k,ids in list(groups.items())[2:]:
        assert [int(labels[j].rsplit("_",1)[1]) for j in ids]==[5101,5102,5103]
    rows,pairs=[],[]
    comp=[(k,"gn4") for k in list(groups)[1:]]
    for v in ("base","tuned"):
        for size in ("1440k","14400k"):
            f=f"{v}_{size}_"
            left=f+("fork" if v=="base" else "robust")
            comp.extend([(left,control) for control in (f+"plain",f+"gru","signed")])
            if size=="14400k":
                comp.append((left,left.replace("14400k","1440k")))
    comp.extend([("tuned_1440k_robust","tuned_1440k_energy"),("tuned_1440k_energy","tuned_1440k_plain")])
    for task in range(5):
        ix=np.arange(512)
        if task:
            ix=ix[ix//8%4==task-1]
        n=len(ix)//8
        by={}
        for name,ids in groups.items():
            y=rms[ix][:,ids].mean(1)
            val=y.reshape(n,8).mean(1)
            by[name]=val
            harm=rms[ix][:,ids]-rms[ix,:1]
            top=int(np.ceil(n*.05))
            rows.append(dict(method=name,task=task,parents=n,seeds=len(ids),histories=len(ix),
                    tracking=val.mean(),worst5=np.sort(val)[-top:].mean(),peak=y.max(),
                    over1=int((harm>1.).sum()),better1=int((harm< -1.).sum()),
                    intervened=int((a[ix][:,ids]!=g[ix][:,ids]).sum())))
        delta=np.stack([by[l]-by[b] for l,b in comp],1)
        ci=intervals(delta)
        for j,(l,b) in enumerate(comp):
            z=delta[:,j]
            loo=(z.sum()-z)/(n-1)
            pairs.append(dict(task=task,method=l,control=b,parents=n,mean=z.mean(),
                 low=ci[0,j],high=ci[1,j],better=int((z< -1.e-8).sum()),worse=int((z>1.e-8).sum()),
                 loo_min=loo.min(),loo_max=loo.max()))
    table("three_summary",rows,write)
    table("three_pairs",pairs,write)
    table("three_runs",seeds,write)
    print("PASS",rms.size,"trajectories",a.size,"decisions",nodes.sum(),"unique prefixes")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
