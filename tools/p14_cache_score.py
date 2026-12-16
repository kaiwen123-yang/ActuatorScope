"""Scores for the command-only response-cache trial at identical 200-slot cutoff."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_tables import OUT,table,hash_file,intervals

PATH=OUT/"p14_cache_stats.npz"
META=OUT/"p14_cache_receipt.json"
ARMS=["gn","fork","plain","gru"]


def extract():
    base=OUT.parent/"local/p14/bank"
    rows=[];configs=[]
    for k in range(4):
        folder=base/str(k)
        final=json.loads((folder/"final.done").read_text())
        assert final["exit"]==0
        configs.append(final["config"])
        for i in range(64*k,64*k+64,8):
            path=folder/f"block_{i:03d}.npz"
            marker=json.loads(path.with_suffix(".done").read_text())
            assert marker==dict(config=final["config"],first=i,exit=0,sha=hash_file(path))
            with np.load(path) as f:
                rms=np.sqrt(((f["y"]-f["ref"][:,None])**2).mean(-1))*1000
                np.testing.assert_array_equal(rms,f["rms"])
                rows.append((f["trace"],rms,f["fill"]))
    t,r,d=map(np.concatenate,zip(*rows))
    np.savez_compressed(PATH,trace=t,cost=r,fill=d)
    META.write_text(json.dumps(dict(configs=configs,sha=hash_file(PATH),
         check=json.loads((base/"checked.json").read_text())),indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads(META.read_text())
    test=meta["check"]
    assert test["hits"]==test["miss"]==32 and test["ticks"]==384 and test["exit"]==0
    assert hash_file(PATH)==meta["sha"] and len(meta["configs"])==4
    src=json.loads((OUT/"p14_exact_receipt.json").read_text())["config"]["paced"]["networks"]
    for i,c in enumerate(meta["configs"]):
        assert c["shard"]==i and c["threads"]=="3" and c["root"]==14121654 and not c["hardware"]
        assert c["cut"]==200 and c["methods"]==ARMS and c["seed"]==5101 and c["code"]==test["sig"]
        assert c["models"]=={k:src[k] for k in ARMS[1:]}
    with np.load(PATH,allow_pickle=False) as f:
        t,y,d=f["trace"],f["cost"],f["fill"]
    assert y.shape==d.shape==(256,8) and np.isfinite(y).all()
    assert (d[:,:4]==0).all() and (d[:,4:]>0).all()
    s=t[:,:,:,0]
    assert s.shape==(256,8,12) and s.min()>=0 and s.max()<=4
    np.testing.assert_array_equal(s==0,t[:,:,:,9]<=0)
    assert (t[:,:,:,13]<=0).all()
    for code in range(5):
        mask=s==code
        np.testing.assert_array_equal(t[:,:,:,1][mask],t[:,:,:,code+2][mask])
    rows=[];pairs=[]
    for task in range(5):
        ix=np.arange(256)
        if task:
            ix=ix[ix//8%4==task-1]
        n=len(ix)//8
        for k in range(8):
            z=t[ix,k]
            status=z[:,:,0]
            rows.append(dict(task=task,cache=k//4,model=ARMS[k%4],parents=n,segments=len(ix),
                   tracking=y[ix,k].mean(),first=int((status[:,0]==0).sum()),
                   slots=status.size,live=int((status==0).sum()),fresh=int((status==1).sum()),
                   preview=int((status==2).sum()),backup=int((status==3).sum()),registered=int((status==4).sum()),
                   fill_ms_p50=np.median(d[ix,k])/1.e6,fill_ms_p99=np.quantile(d[ix,k],.99)/1.e6,
                   ready_first_ms_p50=np.median(z[:,0,9])/1.e6,ready_first_ms_p99=np.quantile(z[:,0,9],.99)/1.e6,
                   debt_ms_p99=np.quantile(z[:,:,7],.99)/1.e6,read_us_p99=np.quantile(z[:,:,10],.99)/1.e3))
        contrasts=[(i+4,i) for i in range(4)]+[(a+off,b+off) for off in (0,4) for a,b in ((1,0),(1,2),(1,3))]
        for label,values in (("rms",y),("first",1.*(s[:,:,0]==0)),("live",(s==0).mean(-1))):
            v=values[ix].reshape(n,8,8).mean(1)
            diff=np.stack([v[:,a]-v[:,b] for a,b in contrasts],axis=1)
            ci=intervals(diff)
            for j,(a,b) in enumerate(contrasts):
                x=diff[:,j]
                loo=(x.sum()-x)/(len(x)-1)
                pairs.append(dict(task=task,metric=label,cache=a//4,model=ARMS[a%4],ref_cache=b//4,control=ARMS[b%4],
                    parents=n,mean=x.mean(),low=ci[0,j],high=ci[1,j],smaller=int((x< -1.e-8).sum()),
                    larger=int((x>1.e-8).sum()),loo_low=loo.min(),loo_high=loo.max()))
    table("cache_summary",rows,write)
    table("cache_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
