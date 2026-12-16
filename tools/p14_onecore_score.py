"""Public 1-core scalar/vector clock comparison with paired chronological trials."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_tables import table,hash_file,intervals,OUT

PATH=OUT/"p14_onecore_stats.npz"
RECEIPT=OUT/"p14_onecore_receipt.json"
NAMES=("gn","fork","plain","gru")


def extract():
    data=[]
    configs=[]
    for shard in range(4):
        folder=OUT.parent/"local/p14/onecore"/str(shard)
        final=json.loads((folder/"final.done").read_text())
        assert final["exit"]==0
        configs.append(final["config"])
        for i in range(shard*64,shard*64+64,8):
            path=folder/f"block_{i:03d}.npz"
            assert json.loads(path.with_suffix(".done").read_text())==dict(config=final["config"],
                             first=i,exit=0,sha=hash_file(path))
            with np.load(path) as z:
                np.testing.assert_array_equal(z["rms"],np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))*1.e3)
                data.append((z["rms"],z["trace"]))
    rms,tr=map(np.concatenate,zip(*data))
    np.savez_compressed(PATH,rms=rms,trace=tr)
    RECEIPT.write_text(json.dumps(dict(config=configs,sha=hash_file(PATH)),indent=2)+"\n",newline="\n")


def score(write):
    receipts=json.loads(RECEIPT.read_text())
    assert receipts["sha"]==hash_file(PATH) and len(receipts["config"])==4
    vec=json.loads((OUT/"p14_runtime_receipt.json").read_text())["config"]["exact"]
    for i,cfg in enumerate(receipts["config"]):
        assert cfg["shard"]==i and cfg["workers"]==1 and cfg["cut"]==200 and cfg["root"]==14121652
        assert cfg["vector"]==vec["base"]["vector"] and cfg["seed"]==5101 and not cfg["hardware"]
        assert cfg["models"]=={k:vec["networks"][k] for k in NAMES[1:]}
    with np.load(PATH,allow_pickle=False) as f:
        r,t=f["rms"],f["trace"]
    assert np.isfinite(r).all() and r.shape==(256,8) and t.shape==(256,8,12,14)
    tier=t[:,:,:,0]
    assert tier.min()>=0 and tier.max()<=4 and (t[:,:,:,13]<=0).all()
    np.testing.assert_array_equal(tier==0,t[:,:,:,9]<=0)
    for rank in range(5):
        where=tier==rank
        np.testing.assert_array_equal(t[:,:,:,1][where],t[:,:,:,rank+2][where])
    rows,pairs=[],[]
    for task in range(5):
        use=np.arange(256)
        if task:
            use=use[(use//8)%4==task-1]
        n=len(use)//8
        for i in range(8):
            x=t[use,i]
            s=x[:,:,0]
            rows.append(dict(task=task,backend="scalar" if i<4 else "vector",model=NAMES[i%4],parents=n,
                segments=len(use),first=int((s[:,0]==0).sum()),slots=s.size,live=int((s==0).sum()),
                fresh=int((s==1).sum()),preview=int((s==2).sum()),backup=int((s==3).sum()),
                registered=int((s==4).sum()),tracking=r[use,i].mean(),
                first_begin_median_ms=np.median(x[:,0,12])/1.e6,
                first_ready_p99_ms=np.quantile(x[:,0,9],.99)/1.e6,
                postpacket_p99_us=np.quantile(x[:,:,9]-x[:,:,12],.99)/1000.,
                debt_p99_ms=np.quantile(x[:,:,7],.99)/1.e6))
        comparisons=[(i+4,i) for i in range(4)]+[(a+s,b+s) for a,b in ((1,0),(1,2),(1,3)) for s in (0,4)]
        for k,z in (("tracking",r),("first_rate",1.*(tier[:,:,0]==0)),("all_rate",(tier==0).mean(-1))):
            p=z[use].reshape(n,8,8).mean(1)
            d=np.stack([p[:,i]-p[:,j] for i,j in comparisons],axis=1)
            ci=intervals(d)
            for col,(i,j) in enumerate(comparisons):
                pairs.append(dict(task=task,metric=k,backend="scalar" if i<4 else "vector",model=NAMES[i%4],
                        other_backend="scalar" if j<4 else "vector",other=NAMES[j%4],parents=n,
                        mean=d[:,col].mean(),low=ci[0,col],high=ci[1,col],
                        smaller=int((d[:,col]< -1.e-8).sum()),larger=int((d[:,col]>1.e-8).sum())))
    table("onecore_summary",rows,write)
    table("onecore_pairs",pairs,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--extract",action="store_true")
    a=p.parse_args()
    if a.extract:
        extract()
    score(a.extract)
