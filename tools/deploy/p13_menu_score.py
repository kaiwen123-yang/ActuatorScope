"""AS-P13CM. Same P13C scoring and grouped draws, with T1 gain use and ablation."""
import argparse
import csv
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import p13_score as audit
from study import atomic, encode, digest, csv_bytes

PREFIX="p13_control_menu_"


def assess(run,drop,out):
    from p13_menu_run import data, inputs, Engine, sim, SEED
    from p13_menu_drop import ablation
    from p13_data import truth49
    engine=Engine(out/"build")
    sim._LIB=engine.lib.rollout
    d=data(128)
    parents=[]
    tags=[]
    timing=[]
    usage=[]
    for path,source in ((run,d),(drop,ablation(d))):
        cfg,x,y,lock=audit.open_run(path)
        assert cfg["root"]==SEED and cfg["cut"]==200
        assert cfg["code"]["p11_step.cpp"]==sim.digest(sim.SRC)
        record=json.loads((path/"frozen.json").read_bytes())
        assert record["visible"]==[inputs(source,i) for i in range(0,len(source["rx"]),32)]
        assert np.array_equal(source["gain"][0],cfg["menu"])
        if path==run:
            pilot=json.loads((path/"pilot.json").read_bytes())
            assert pilot["outputs"]==record["outputs"][:1] and pilot["visible"]==record["visible"][:1]
        source["labels"]=sim.simulate(source["cut"],source["params"],source["plan"],source["gain"])[0]
        target=np.concatenate([truth49({k:v[i:i+32] for k,v in source.items()})
                               for i in range(0,len(source["rx"]),32)])
        np.testing.assert_array_equal(target[:,::8],source["labels"])
        block,times=audit.audit(cfg,x,y,source,target)
        if path==drop:
            block["task"]=1
        else:
            usage=negative_usage(cfg,x,source)
        parents.append(block)
        timing.extend(times)
        tags.append(dict(config=cfg,lock=lock))
        print("PASS",cfg["panel"],"histories",len(source["rx"]),"rolling paths",len(block)*8,flush=True)
    return parents,timing,usage,tags


def negative_usage(cfg,x,raw):
    # Count actual first-segment actions from the issue log. Never count a
    # hypothetical second-stage index as if it had been executed.
    ids=np.flatnonzero(raw["parent"]%4==0)
    assert len(ids)==256
    rows=[]
    for m,method in enumerate(cfg["methods"]):
        for j,profile in enumerate(cfg["profiles"]):
            tags={name:x[ids,m,j,:,k] for k,name in enumerate(cfg["fields"])}
            status=tags["status"]
            action=tags["action"]
            chosen=np.where(status<3,action,0).astype(int)
            gain=raw["gain"][ids[:,None],chosen]
            for i in range(len(ids)//8):
                sl=slice(i*8,i*8+8)
                neg=gain[sl]<0
                rows.append(dict(method=method,profile=profile,parent=int(raw["parent"][ids[8*i]]),
                    first_ok=int((status[sl,0]<3).sum()),first_negative=int(neg[:,0].sum()),
                    later_ok=int((status[sl,1:]<3).sum()),later_negative=int(neg[:,1:].sum()),
                    minus40=int((gain[sl]==-.4).sum()),minus20=int((gain[sl]==-.2).sum()),
                    main_negative=int((neg&(status[sl]==0)).sum()),
                    fallback_negative=int((neg&(status[sl]>0)).sum()),
                    any_negative=int(neg.any(1).sum())))
    return rows


def ablated(main,drop,usage):
    out=[]
    rng=np.random.default_rng(111217)
    draws=rng.integers(32,size=(10000,32))
    for method in sorted(set(main["method"])):
        for profile in ("ideal","clock","cap4"):
            def subset(rows):
                return rows[(rows["method"]==method)&(rows["profile"]==profile)&(rows["task"]==1)]
            a,b=subset(main),subset(drop)
            assert len(a)==len(b)==32 and np.array_equal(a["parent"],b["parent"])
            sub=[r for r in usage if r["method"]==method and r["profile"]==profile]
            assert [int(r["parent"]) for r in sub]==list(range(0,128,4))
            def total(k):
                return sum(int(r[k]) for r in sub)
            assert total("first_negative")+total("later_negative")==total("minus40")+total("minus20")
            assert total("main_negative")+total("fallback_negative")==total("minus40")+total("minus20")
            assert total("first_ok")+total("later_ok")==int(a["attempted"].sum()-a["failure"].sum())
            d=(a["sum"]-b["sum"])/8
            valid_a=a["complete"].sum()==256
            valid_b=b["complete"].sum()==256
            if valid_a and valid_b:
                delta=d.mean()
                lo,hi=np.quantile(d[draws].mean(1),[.025,.975])
                better,worse=int((d<-1e-7).sum()),int((d>1e-7).sum())
                loo=(d.sum()-d)/31
                low,high=loo.min(),loo.max()
            else:
                delta=lo=hi=better=worse=low=high="NA"
            out.append(dict(method=method,profile=profile,parents=32,histories=256,
                completed=int(a["complete"].sum()),nonnegative_completed=int(b["complete"].sum()),
                with_negative=a["sum"].mean()/8 if valid_a else "NA",
                masked=b["sum"].mean()/8 if valid_b else "NA",delta=delta,lo=lo,hi=hi,
                better=better,worse=worse,leave1_low=low,leave1_high=high,
                once_delta=(a["first"]-b["first"]).mean() if profile=="ideal" else "NA",
                **{k:total(k) for k in sub[0] if k not in ("method","profile","parent")}))
    return out


def build(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    (p,d),times,use,tags=assess(args.run,args.drop,out)
    report,pairs=audit.aggregate(p)
    ab=ablated(p,d,use)
    buf=io.BytesIO()
    np.savez_compressed(buf,parents=p,no_negative=d)
    files={}
    for file,content in (("parents.npz",buf.getvalue()),("summary.csv",csv_bytes(report)),
        ("pairs.csv",csv_bytes(pairs)),("timing.csv",csv_bytes([r for r in times if r["panel"]=="M"])),
        ("drop_timing.csv",csv_bytes([r for r in times if r["panel"]=="T"])),
        ("negative.csv",csv_bytes(ab)),("usage.csv",csv_bytes(use))):
        files[file]=digest(content)
        atomic(out/(PREFIX+file),content)
    atomic(out/(PREFIX+"receipt.json"),encode(dict(runs=tags,files=files)))


def validate(folder):
    with patch.object(audit,"PREFIX",PREFIX):
        audit.validate(folder)
    with np.load(folder/(PREFIX+"parents.npz"),allow_pickle=False) as f:
        p,d=f["parents"],f["no_negative"]
    def read(key):
        with (folder/(PREFIX+key+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    signed=ablated(p,d,read("usage"))
    for a,b in zip(signed,read("negative"),strict=True):
        for k,v in a.items():
            if isinstance(v,str):
                assert v==b[k]
            else:
                np.testing.assert_allclose(float(b[k]),v,rtol=1.e-8,atol=1.e-8)
    for r in read("drop_timing"):
        if r["phase"]=="all":
            group=d[(d["method"]==r["method"])&(d["profile"]==r["profile"])]
            assert int(r["attempted"])==group["attempted"].sum()
            assert int(r["primary"])==group["final"].sum()
    print("PASS",len(d),"post-hoc T1 parent rows and",len(signed),"negative-gain contrasts")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path)
    cli.add_argument("--drop",type=Path)
    cli.add_argument("--out",type=Path,default=audit.ROOT/"results")
    args=cli.parse_args()
    if args.run:
        build(args)
    validate(args.out)
