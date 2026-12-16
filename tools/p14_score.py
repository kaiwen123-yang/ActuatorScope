"""Public evaluation of timed P14 episodes. No imputation of terminated episodes."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_tables import OUT,hash_file,intervals,table

WORK=OUT.parent/"local/p14/runs"
LIST=["gn","finite","fork","plain","gru","shift","fork1","plain1","gru1","fork3","plain3","gru3"]
LIMIT=[0,12,12,12,12,12,1,1,1,3,3,3]
PAIRS=[(i,0) for i in range(1,len(LIST))]+[(2,k) for k in (1,3,4,5,6,9)]+[
        (j,k) for j in (6,9) for k in (j+1,j+2)]
STAGES=["status","action","proposed","gn","preview","backup","registered",
        "debt_ns","gn_ready_ns","ready_ns","readout_ns","packet_ns","start_ns","slot_ns"]


def extract(version):
    result={}
    configs={}
    for profile,n in (("ideal",128),("paced",32)):
        folder=WORK/version/profile
        configs[profile]=json.loads((folder/"worker_0/final.done").read_text())["config"]
        cfg=configs[profile]
        for shard in range(cfg["parts"]):
            assert json.loads((folder/f"worker_{shard}/final.done").read_text())==dict(config=cfg,shard=shard,exit=0)
        chunks=[]
        for first in range(0,n,4):
            f=folder/f"part_{first:04d}.npz"
            marker=json.loads(f.with_suffix(".done").read_text())
            assert marker==dict(config=cfg,first=first,sha=hash_file(f),exit=0)
            with np.load(f) as z:
                value=np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))*1000
                np.testing.assert_array_equal(value,z["cost"])
                chunks.append((value,z["trace"]))
        result[profile+"_cost"],result[profile+"_trace"]=map(np.concatenate,zip(*chunks))
    path=OUT/f"p14_{version}_stats.npz"
    np.savez_compressed(path,**result)
    (OUT/f"p14_{version}_receipt.json").write_text(json.dumps(dict(sha=hash_file(path),config=configs),
                indent=2,sort_keys=True)+"\n",newline="\n")


def read(version,profile):
    path=OUT/f"p14_{version}_stats.npz"
    receipt=json.loads((OUT/f"p14_{version}_receipt.json").read_text())
    assert hash_file(path)==receipt["sha"]
    cfg=receipt["config"][profile]
    assert cfg["methods"]==LIST and cfg["labels"]==STAGES and cfg["seed"]==5101
    assert cfg["noise"]==cfg["base"]["root"]==14121652 and not cfg["hardware"]
    assert cfg["networks"]==receipt["config"]["ideal"]["networks"]
    assert cfg["margin"]==.03 and cfg["base"]["cut"]==200 and cfg["parts"]==4
    with np.load(path,allow_pickle=False) as z:
        cost=z[profile+"_cost"]
        trace=z[profile+"_trace"]
    n=128 if profile=="ideal" else 32
    assert cost.shape==(8*n,len(LIST)) and trace.shape==(*cost.shape,12,len(STAGES))
    status=trace[:,:,:,0]
    a=trace[:,:,:,1]
    assert status.min()>=-1 and status.max()<=5 and a.max()<=6
    assert np.array_equal(np.isfinite(cost),(a>=0).all(-1))
    if profile=="ideal":
        assert (status==0).all() and (a==trace[:,:,:,2]).all()
        for j in range(1,len(LIST)):
            eq=(a[:,j]==a[:,0]).all(1)
            np.testing.assert_array_equal(cost[eq,j],cost[eq,0])
        for j in (6,9):
            for k in range(3):
                np.testing.assert_array_equal(a[:,j+k,:LIMIT[j]],a[:,2+k,:LIMIT[j]])
    else:
        for tier,field in enumerate((2,3,4,5,6)):
            mask=status==tier
            np.testing.assert_array_equal(a[mask],trace[:,:,:,field][mask])
            assert (trace[:,:,:,13][mask]<=0).all()
        ok=status>=0
        assert ((status==0)[ok]==(trace[:,:,:,9][ok]<=0)).all()
        assert (trace[:,:,:,12][ok]>=-1000000).all()
        assert (trace[:,:,:,10][ok]>=0).all()
        for j,lim in enumerate(LIMIT):
            t=trace[:,j,lim:]
            assert np.all(t[:,:,2]==t[:,:,3])
            assert (t[:,:,10][t[:,:,0]>=0]==0).all()
    return cost,trace


def pair_rows(cost,comp):
    data=cost.reshape(len(cost)//8,8,-1).mean(1)
    diff=np.stack([data[:,a]-data[:,b] for a,b in comp],axis=1)
    valid=np.isfinite(diff).all(0)
    ci=np.full((2,len(comp)),np.nan)
    if valid.any():
        ci[:,valid]=intervals(diff[:,valid])
    for i,(a,b) in enumerate(comp):
        d=diff[:,i]
        loo=(d.sum()-d)/(len(d)-1)
        x=(d.mean(),ci[0,i],ci[1,i],loo.min(),loo.max(),int((d< -1.e-8).sum()),
           int((d>1.e-8).sum()),int((cost[:,a]-cost[:,b]>1).sum()),(cost[:,a]-cost[:,b]).max())
        names=("mean","low","high","loo_min","loo_max","better","worse","over1","max_harm")
        yield dict(method=LIST[a],control=LIST[b],parents=len(d),complete=int(np.isfinite(d).sum()),
                   **dict(zip(names,x if valid[i] else ["NA"]*len(names))))


def score(version,write):
    summary,pairs,timing=[],[],[]
    for profile in ("ideal","paced"):
        r,tr=read(version,profile)
        for task in range(5):
            idx=np.arange(len(r))
            if task:
                idx=idx[(idx//8)%4==task-1]
            for j,method in enumerate(LIST):
                c=r[idx,j]
                t=tr[idx,j]
                s=t[:,:,0]
                complete=np.isfinite(c).all()
                parents=c.reshape(-1,8).mean(1)
                high=int(np.ceil(.05*len(parents)))
                planned=np.broadcast_to(np.arange(12)<LIMIT[j],s.shape)
                submitted=s==0
                summary.append(dict(profile=profile,task=task,method=method,parents=len(parents),
                    paths=len(c),completed=int(np.isfinite(c).sum()),tracking=c.mean() if complete else "NA",
                    worst5=np.sort(parents)[-high:].mean() if complete else "NA",
                    changes=int(((t[:,:,1]!=t[:,:,3])&(s==0)).sum()),slots=s.size,scheduled=int(planned.sum()),
                    live=int((planned&submitted).sum()),planned_gn=int((~planned&submitted).sum()),
                    fallback_gn=int((s==1).sum()),preview=int((s==2).sum()),backup=int((s==3).sum()),
                    registered=int((s==4).sum()),missing=int((s==5).sum()),aborted=int((s<0).sum())))
            for row in pair_rows(r[idx],PAIRS):
                pairs.append(dict(profile=profile,task=task,**row))
        if profile=="paced":
            for j,method in enumerate(LIST):
                x=tr[:,j]
                for title,sl in (("first",slice(0,1)),("later",slice(1,12)),("all",slice(0,12))):
                    z=x[:,sl]
                    active=np.broadcast_to((np.arange(12)[sl]<LIMIT[j]),z.shape[:2])
                    status=z[:,:,0]
                    use=(status>=0)&active
                    started=z[status>=0]
                    dur=z[:,:,10][use]/1.e3
                    total=(z[:,:,9][use]-z[:,:,12][use])/1.e3
                    quant=lambda a,q:np.quantile(a,q) if a.size else "NA"
                    timing.append(dict(method=method,stage=title,scheduled=int(active.sum()),called=len(dur),
                        issued=int(((status==0)&active).sum()),read_us_med=quant(dur,.5),read_us_p99=quant(dur,.99),
                        read_us_p999=quant(dur,.999),read_max_us=quant(dur,1.),
                        postpacket_us_p99=quant(total,.99),packet_p99_us=quant(started[:,11],.99)/1000.,
                        debt_p99_ms=quant(started[:,7],.99)/1.e6,ready_p99_ms=quant(started[:,9],.99)/1.e6))
    table(version+"_summary",summary,write)
    table(version+"_pairs",pairs,write)
    table(version+"_timing",timing,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("version",choices=["approx","exact"])
    cli.add_argument("--extract",action="store_true")
    args=cli.parse_args()
    if args.extract:
        extract(args.version)
    score(args.version,args.extract)
