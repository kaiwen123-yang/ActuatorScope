"""Independent timed-control audit and compact AS-P13C parent tables.

The no-argument check uses only the repository and NumPy.
"""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from study import atomic, encode, digest, csv_bytes, longest

ROOT=Path(__file__).resolve().parents[2]
PREFIX="p13_control_"
NA="NA"
DTYPE=np.dtype([("panel","U1"),("cut","i2"),("profile","U8"),("method","U12"),
                ("parent","i2"),("task","i1"),("complete","i1"),("sum","f8"),("peak","f8"),
                ("first","f8"),("first_peak","f8"),("attempted","i2"),("final","i2"),
                ("preview","i2"),("g0","i2"),("failure","i2"),("changed","i2")])
PAIRS=(
    ("signed4_49","GN4_49"),("signed4_49","old4_49"),("signed4_49","GN1_49"),
    ("signed4_49","signed1_49"),("GN4_49","old4_49"),("GN4_49","GN1_49"),
    ("GN4_49","G0_49"),("GN4_49","GN4_7"),("old4_49","G0_49"),
    ("signed1_49","GN1_49"),("signed4_49","GN4_7"))


def open_run(run):
    cfg=json.loads((run/"manifest.json").read_bytes())
    lock=json.loads((run/"frozen.json").read_bytes())
    assert digest(encode(cfg))==lock["config"] and lock["status"]=="frozen" and lock["exit"]==0
    assert not cfg["hardware"] and not cfg["calibration"] and len(lock["outputs"])*4==cfg["parents"]
    pieces=[]
    for i,h in enumerate(lock["outputs"]):
        path=run/f"batch_{i*32:04d}.npz"
        assert digest(path.read_bytes())==h
        assert json.loads(path.with_suffix(".done").read_bytes())==dict(
            config=lock["config"],start=i*32,exit=0,sha=h)
        with np.load(path,allow_pickle=False) as f:
            pieces.append((f["trace"],f["truth"]))
    a,b=map(np.concatenate,zip(*pieces))
    assert a.shape==(cfg["parents"]*8,len(cfg["methods"]),3,12,len(cfg["fields"]))
    assert b.shape==(*a.shape[:3],200)
    return cfg,a,b,digest(encode(lock))


def timing(trace,cfg):
    x={k:trace[...,j] for j,k in enumerate(cfg["fields"])}
    status=x["status"]
    active=np.isfinite(status)
    assert active[:,0].all() and np.array_equal(active[:,1:],status[:,:-1]<3)
    assert np.isfinite(trace[active]).all()
    charge=x["stage0_ns"]+x["stage1_ns"]+x["stage2_ns"]+x["last_ns"]
    np.testing.assert_array_equal(charge,x["service_ns"])
    prev=np.full(len(trace),-(240-cfg["cut"])*1.e6)
    for k in range(12):
        idx=active[:,k]
        local=lambda key:x[key][idx,k]
        deadline=k*17.e6
        release=deadline-((240-cfg["cut"])*1.e6 if k==0 else 17.e6)
        begin=np.maximum(release,prev[idx])
        np.testing.assert_array_equal(begin-release,local("backlog_ns"))
        base=begin+local("stage0_ns")
        raw=base+local("stage1_ns")
        last=np.maximum(raw+local("stage2_ns"),deadline-1.e6)+local("last_ns")
        for name,stamp in zip(("ready0_ns","ready1_ns","ready2_ns"),(base,raw,last)):
            np.testing.assert_array_equal(local(name),stamp-deadline)
        prev[idx]=last
    return x,active


def replay(data,picks,actual):
    from p11_family import simulate
    n=len(picks)
    alive=np.ones(n,dtype=bool)
    s=data["cut"].copy()
    for k,t in enumerate(range(0,200,17)):
        j=picks[:,k]
        alive &= (j>=0)&(j<7)
        j=np.where(alive,j,0).astype(int)
        menu=data["plan"][np.arange(n),j,t:t+17]
        gain=data["gain"][np.arange(n),j]
        y,z,_=simulate(s,data["params"],menu[:,None],gain[:,None])
        s=z[:,0]
        np.testing.assert_array_equal(y[alive,0],actual[alive,t:t+17])
        assert np.isnan(actual[~alive,t:t+17]).all()
    return alive


def distribution(x,k):
    assert np.isfinite(x).all()
    return {k+"_"+level:v for level,v in zip(("p50","p95","p99","p999","max"),
                                              np.quantile(x,[.5,.95,.99,.999,1.]))}


def audit(cfg,a,b,data,once):
    parent,times=[],[]
    panel=cfg["panel"]
    cutoff=cfg["cut"]
    n=cfg["parents"]*8
    t=np.arange(12)
    assert n==len(data["cut"])
    for m,name in enumerate(cfg["methods"]):
        initial=a[:,m,0,0,cfg["fields"].index("pair")].astype(int)
        assert ((initial>=0)&(initial<49)).all()
        # A one-shot score keeps both planned pieces, not just the first index.
        first_err=1000*(once[np.arange(n),initial]-data["ref"])
        for j,profile in enumerate(cfg["profiles"]):
            x,valid=timing(a[:,m,j],cfg)
            status=x["status"]
            limit=np.where(t==0,240-cutoff,4 if profile=="cap4" else 17)*1.e6
            base=(x["ready0_ns"]<=0)&(x["stage0_ns"]<=limit)
            preview=(x["ready1_ns"]<=0)&(x["stage0_ns"]+x["stage1_ns"]<=limit)
            complete=(x["ready2_ns"]<=0)&(x["service_ns"]<=limit)
            expected=np.where(complete,0,np.where(preview,1,np.where(base,2,3)))
            if profile=="ideal":
                expected[:]=0
            np.testing.assert_array_equal(status[valid],expected[valid])
            chosen=np.where(status==0,x["best"],np.where(status==1,x["preview"],
                                 np.where(status==2,x["backup"],-1)))
            np.testing.assert_array_equal(chosen[valid],x["action"][valid])
            np.testing.assert_array_equal(x["best"][valid],x["pair"][valid]//7)
            if name=="GN4_7":
                assert (x["pair"][valid]%8==0).all()
            if "signed" not in name and name!="dir4_49":
                np.testing.assert_array_equal(x["pair"][valid],x["nominal_pair"][valid])
            alive=replay(data,x["action"],b[:,m,j])
            assert np.array_equal(~alive,(status==3).any(1))
            e=1000*(b[:,m,j]-data["ref"])
            for i in range(cfg["parents"]):
                sl=slice(8*i,8*i+8)
                measured=e[sl][alive[sl]]
                stat=status[sl]
                changed=((stat>0)&(stat<3)&(x["action"][sl]!=x["best"][sl])).sum()
                parent.append((panel,cutoff,profile,name,int(data["parent"][8*i]),i%4+1,
                               alive[sl].sum(),np.sqrt(np.mean(measured**2,axis=-1)).sum(),
                               np.max(np.abs(measured),axis=-1).sum(),
                               np.sqrt(np.mean(first_err[sl]**2,axis=-1)).mean(),
                               np.max(np.abs(first_err[sl]),axis=-1).mean(),
                               valid[sl].sum(),*((stat==tier).sum() for tier in range(4)),changed))
            if profile=="ideal":
                continue
            for phase in ("first","later","all"):
                use=t==0 if phase=="first" else t>0 if phase=="later" else t>=0
                mask=valid & use
                queue=x["ready2_ns"][mask]/1.e6+1.
                times.append(dict(panel=panel,cut=cutoff,method=name,profile=profile,phase=phase,
                    scheduled=int(use.sum())*n,attempted=int(mask.sum()),
                    **{key:int((status[mask]==tier).sum())
                       for tier,key in enumerate(("primary","preview","G0","unavailable"))},
                    late=int((queue>1.).sum()),over_service=int((x["service_ns"]>limit)[mask].sum()),
                    consecutive_late=max(longest(v[use]>0) for v in x["ready2_ns"]),
                    consecutive_not_primary=max(longest(v[use]>0) for v in status),
                    **distribution(x["service_ns"][mask]/1.e6,"service"),
                    **distribution(queue,"queue"),
                    **{key:np.quantile(x[key+"_ns"][mask]/1.e6,.99)
                       for key in ("stage0","stage1","stage2","last","backlog")}))
    return np.asarray(parent,dtype=DTYPE),times


def aggregate(records):
    groups={}
    for panel,cut,profile,method in sorted(set(map(tuple,records[["panel","cut","profile","method"]].tolist()))):
        mask=((records["panel"]==panel)&(records["cut"]==cut)
              &(records["profile"]==profile)&(records["method"]==method))
        group=records[mask]
        assert (group["parent"]==np.arange(len(group))+(512 if panel=="V" else 0)).all()
        assert (group["task"]==1+np.arange(len(group))%4).all()
        assert (group["attempted"]==sum(group[k] for k in ("final","preview","g0","failure"))).all()
        assert (group["complete"]+group["failure"]==8).all()
        groups[panel,cut,profile,method]=group
    summary,pairs=[],[]
    generator=np.random.default_rng(111217)
    weights={}
    for key,group in groups.items():
        panel,cut,profile,method=key
        for task in range(5):
            mask=group["task"]==task if task else group["task"]>0
            rows=group[mask]
            n=len(rows)
            if n not in weights:
                sample=generator.integers(n,size=(10000,n))
                weights[n]=np.bincount((sample+np.arange(10000)[:,None]*n).ravel(),
                                        minlength=sample.size).reshape(-1,n)/n
            total=int(rows["complete"].sum())
            full=total==8*n
            pooled=rows["sum"]/8
            summary.append(dict(panel=panel,cut=cut,profile=profile,method=method,task=task,
                    parents=n,histories=n*8,complete=total,tracking=pooled.mean() if full else NA,
                    extreme_parent=pooled.max() if full else NA,
                    worst5pct=np.mean(np.sort(pooled)[-int(np.ceil(.05*n)):]) if full else NA,
                    peak=rows["peak"].mean()/8 if full else NA,
                    completed_only=rows["sum"].sum()/total if total else NA,
                    initial_pair=rows["first"].mean() if profile=="ideal" else NA,
                    **{k:int(rows[k].sum()) for k in
                     ("attempted","final","preview","g0","failure","changed")}))
            comparisons=[("method",(panel,cut,profile,r)) for a,r in PAIRS if method==a]
            if cut==200:
                comparisons.append(("cut",(panel,223,profile,method)))
            if profile!="ideal":
                comparisons.append(("delay",(panel,cut,"ideal",method)))
            for contrast,other in comparisons:
                if other not in groups:
                    continue
                alt=groups[other][mask]
                for metric in (("rolling","first") if profile=="ideal" else ("rolling",)):
                    available=full and (alt["complete"]==8).all()
                    if available:
                        diff=pooled-alt["sum"]/8 if metric=="rolling" else rows["first"]-alt["first"]
                        lo,hi=np.quantile(weights[n]@diff,[.025,.975])
                        avg=diff.mean()
                        gains=int((diff<-1.e-7).sum())
                        losses=int((diff>1.e-7).sum())
                        if n>1:
                            loo=(diff.sum()-diff)/(n-1)
                            least,most=loo.min(),loo.max()
                        else:
                            least=most=NA
                    else:
                        avg=lo=hi=gains=losses=least=most=NA
                    pairs.append(dict(panel=panel,cut=cut,profile=profile,method=method,task=task,
                        contrast=contrast,reference=other[3],reference_cut=other[1],reference_profile=other[2],
                        metric=metric,parents=n,delta=avg,lo=lo,hi=hi,better=gains,worse=losses,
                        leave1_low=least,leave1_high=most))
    return summary,pairs


def build(args):
    from p13_run import data,Engine,sim
    from p13_data import truth49
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    eng=Engine(out/"build")
    sim._LIB=eng.lib.rollout
    records,table,tags=[],[],[]
    for run in args.runs:
        cfg,a,b,h=open_run(run)
        assert cfg["input"]==sim.digest(args.q_done if cfg["panel"]=="Q" else sim.WORK/"validation.npz")
        assert cfg["code"]["p11_step.cpp"]==sim.digest(sim.SRC)
        d=data(cfg["panel"],cfg["parents"],cfg["cut"],args.q_done)
        labels=np.concatenate([truth49({k:v[i:i+32] for k,v in d.items()})
                               for i in range(0,len(d["rx"]),32)])
        np.testing.assert_array_equal(labels[:,::8],d["labels"])
        parent,times=audit(cfg,a,b,d,labels)
        records.append(parent)
        table.extend(times)
        tags.append(dict(config=cfg,lock=h))
        print("validated",cfg["panel"],cfg["cut"],len(parent)*8,"rolling paths",flush=True)
        del a,b,d,labels
    all_rows=np.concatenate(records)
    summary,pairs=aggregate(all_rows)
    buf=io.BytesIO()
    np.savez_compressed(buf,parents=all_rows)
    files={}
    for name,payload in (("summary.csv",csv_bytes(summary)),("pairs.csv",csv_bytes(pairs)),
                         ("timing.csv",csv_bytes(table)),("parents.npz",buf.getvalue())):
        files[name]=digest(payload)
        atomic(out/(PREFIX+name),payload)
    atomic(out/(PREFIX+"receipt.json"),encode(dict(runs=tags,files=files)))


def validate(out):
    receipt=json.loads((out/(PREFIX+"receipt.json")).read_bytes())
    for name,expected in receipt["files"].items():
        raw=(out/(PREFIX+name)).read_bytes()
        if name.endswith(".csv"):
            raw=raw.replace(b"\r\n",b"\n")
        assert digest(raw)==expected
    def read(name):
        with (out/(PREFIX+name+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    with np.load(out/(PREFIX+"parents.npz"),allow_pickle=False) as f:
        p=f["parents"]
    assert p.dtype==DTYPE
    report,pairs=aggregate(p)
    for tag,rows in (("summary",report),("pairs",pairs)):
        official=read(tag)
        assert len(official)==len(rows)
        for left,right in zip(official,rows):
            assert set(left)==set(right)
            for k,v in right.items():
                if isinstance(v,str):
                    assert v==left[k]
                elif not np.isclose(float(left[k]),v,rtol=1.e-8,atol=1.e-8):
                    raise ValueError((tag,k,v,left[k]))
    latency=read("timing")
    for row in latency:
        counts=[int(row[k]) for k in ("primary","preview","G0","unavailable")]
        assert sum(counts)==int(row["attempted"])<=int(row["scheduled"])
        if row["phase"]=="all":
            entry=next(r for r in report if r["task"]==0 and
                       all(str(r[k])==row[k] for k in ("panel","cut","method","profile")))
            assert [entry[k] for k in ("final","preview","g0","failure")]==counts
        for k in ("service","queue"):
            t=[float(row[k+"_"+q]) for q in ("p50","p95","p99","p999","max")]
            assert min(t)>=0 and np.isfinite(t).all() and sorted(t)==t
    print("PASS",len(p),"parent rows,",len(report),"controls,",len(pairs),
          "paired comparisons,",len(latency),"timings")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path)
    cli.add_argument("--out",type=Path,default=ROOT/"results")
    cli.add_argument("--q-done",type=Path)
    args=cli.parse_args()
    if args.runs:
        build(args)
    validate(args.out)
