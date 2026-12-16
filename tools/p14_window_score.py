"""Audit windows from frozen, independent simulated execution paths on both roots."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_score import read,LIST
from p14_tables import table,hash_file,OUT,intervals

ROOT=OUT.parent/"local/p14"
ARMS=["gn","fork","plain","gru"]
FIELDS=["tier","action","proposed","gn","preview","backup","registered",
        "debt_ns","ready_ns","head_ns","packet_time_ns","stamp_ns","started_ns"]
PLANS=(("initial","windows",32,14121652),("repeat","window_repeat",64,14121653))


def extract(tag,folder,n,seed):
    target=ROOT/folder
    parts={};manifest=[]
    for i in range(n//8):
        path=target/str(i)
        final=json.loads((path/"final.done").read_text())
        assert final["exit"]==0
        if tag=="repeat":
            assert json.loads((path/"late/final.done").read_text())==final
        cfg=final["config"]
        manifest.append(cfg)
        for profile in ("early_ideal","late_ideal","paced"):
            if profile=="late_ideal" and tag=="initial":
                continue
            step=32 if profile=="late_ideal" else 8
            for first in range(64*i,64*i+64,step):
                file=path/f"{profile}_{first:03d}.npz"
                expected=dict(config=cfg,first=first,profile=profile,exit=0,sha=hash_file(file))
                assert json.loads(file.with_suffix(".done").read_text())==expected
                with np.load(file) as z:
                    rms=z["rms"]
                    np.testing.assert_array_equal(rms,1000*np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1)))
                    parts.setdefault(profile,[]).append(rms)
                    if profile=="paced":
                        parts.setdefault("trace",[]).append(z["trace"])
    arr={k:np.concatenate(v) for k,v in parts.items()}
    if tag=="initial":
        c,t=read("exact","ideal")
        arr["late_ideal"]=c[:256,[LIST.index(s) for s in ARMS]]
    out=OUT/f"p14_window_{tag}.npz"
    np.savez_compressed(out,**arr)
    (OUT/f"p14_window_{tag}.json").write_text(json.dumps(dict(config=manifest,sha=hash_file(out)),
                     indent=2)+"\n",newline="\n")


def score(sets,write):
    rows=[];pairs=[];timing=[]
    old=json.loads((OUT/"p14_exact_receipt.json").read_text())["config"]["ideal"]["networks"]
    for tag,folder,n,seed in sets:
        file=OUT/f"p14_window_{tag}.npz"
        receipt=json.loads(file.with_suffix(".json").read_text())
        assert receipt["sha"]==hash_file(file) and len(receipt["config"])==n//8
        for i,c in enumerate(receipt["config"]):
            assert c["root"]==c["split"]["root"]==seed and c["shard"]==i
            assert c["cuts"]==[177,200] and c["methods"]==ARMS and c["fields"]==FIELDS
            assert c["seed"]==5101 and not c["hardware"] and c["thread_limit"]=="3"
            assert c["models"]=={k:old[k] for k in ARMS[1:]}
        with np.load(file,allow_pickle=False) as f:
            ideal=np.concatenate((f["early_ideal"],f["late_ideal"]),axis=1)
            timed,tr=f["paced"],f["trace"]
        if tag=="initial":
            np.testing.assert_array_equal(ideal[:,4:],read("exact","ideal")[0][:256,[0,2,3,4]])
        assert tr.shape==(n*8,8,12,len(FIELDS)) and ideal.shape==timed.shape==(8*n,8)
        assert np.isfinite(ideal).all() and np.isfinite(timed).all()
        tier=tr[...,0]
        assert (tier>=0).all() and (tier<=4).all() and (tr[...,11]<=0).all()
        np.testing.assert_array_equal(tier==0,tr[...,8]<=0)
        for k in range(5):
            use=tier==k
            np.testing.assert_array_equal(tr[...,1][use],tr[...,2+k][use])
        for j in range(8):
            z=tr[:,j]
            for label,sl in (("first",slice(0,1)),("later",slice(1,12)),("all",slice(0,12))):
                x=z[:,sl]
                timing.append(dict(root=tag,cut=177 if j<4 else 200,method=ARMS[j%4],stage=label,
                     slots=x[:,:,0].size,live=int((x[:,:,0]==0).sum()),
                     begin_p50_ms=np.median(x[:,:,12])/1.e6,begin_p99_ms=np.quantile(x[:,:,12],.99)/1.e6,
                     ready_p99_ms=np.quantile(x[:,:,8],.99)/1.e6,packet_p99_us=np.quantile(x[:,:,10],.99)/1.e3,
                     debt_p99_ms=np.quantile(x[:,:,7],.99)/1.e6))
        for task in range(5):
            ids=np.arange(8*n)
            if task:
                ids=ids[ids//8%4==task-1]
            count=len(ids)//8
            for j in range(8):
                z=tier[ids,j]
                costs=timed[ids,j]
                delta=costs-ideal[ids,j]
                rows.append(dict(root=tag,task=task,cut=177 if j<4 else 200,method=ARMS[j%4],
                     parents=count,segments=len(ids),slots=z.size,first=int((z[:,0]==0).sum()),live=int((z==0).sum()),
                     fresh=int((z==1).sum()),preview=int((z==2).sum()),backup=int((z==3).sum()),
                     registered=int((z==4).sum()),missing=0,ideal=ideal[ids,j].mean(),clock=costs.mean(),
                     clock_minus_ideal=delta.mean(),worst5=np.sort(costs.reshape(count,8).mean(1))[-int(np.ceil(.05*count)):].mean()))
            comparisons=[(j,j+4) for j in range(4)]+[(s+a,s+b) for s in (0,4)
                      for a,b in ((1,0),(1,2),(1,3),(2,0),(3,0))]
            for name,metric in (("clock",timed),("ideal",ideal),("first_rate",1.*(tier[:,:,0]==0)),
                                 ("live_rate",(tier==0).mean(2))):
                d=np.stack([metric[ids,j]-metric[ids,k] for j,k in comparisons],1)
                d=d.reshape(count,8,-1).mean(1)
                ci=intervals(d)
                for col,(j,k) in enumerate(comparisons):
                    x=d[:,col]
                    loo=(x.sum()-x)/(count-1)
                    pairs.append(dict(root=tag,task=task,metric=name,parents=count,
                          method=ARMS[j%4],cut=177 if j<4 else 200,
                          reference=ARMS[k%4],other_cut=177 if k<4 else 200,
                          mean=x.mean(),low=ci[0,col],high=ci[1,col],smaller=int((x< -1.e-8).sum()),
                          larger=int((x>1.e-8).sum()),loo_low=loo.min(),loo_high=loo.max()))
    table("window_summary",rows,write)
    table("window_pairs",pairs,write)
    table("window_timing",timing,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    args=cli.parse_args()
    if args.extract:
        for entry in PLANS:
            extract(*entry)
    score(PLANS,args.extract)
