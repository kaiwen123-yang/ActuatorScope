"""AS-P13CS audit. All public calculations use stored whole-parent statistics."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from p13_score import ROOT,NA,open_run,replay,distribution
from study import atomic, csv_bytes, encode, digest, longest

PREFIX="p13_control_queue_"
ROW=np.dtype([("group","U2"),("profile","U9"),("model","U10"),("parent","i2"),("task","i1"),
              ("finished","i1"),("loss","f8"),("reserve","f8"),("peak","f8"),("n","i2"),
              ("primary","i2"),("preview","i2"),("g0","i2"),("prebook","i2"),("none","i2"),
              ("protected","i1"),("changed","i2")])


def rms(x):
    return 1000.*np.sqrt(np.mean(x**2,axis=-1))


def get(run):
    cfg=json.loads((run/"manifest.json").read_bytes())
    info=json.loads((run/"frozen.json").read_bytes())
    assert info["config"]==digest(encode(cfg)) and info["exit"]==0 and info["status"]=="frozen"
    assert cfg["parents"]==4*len(info["outputs"])
    chunks=[]
    for i,h in enumerate(info["outputs"]):
        path=run/f"batch_{i*32:04d}.npz"
        assert digest(path.read_bytes())==h
        assert json.loads(path.with_suffix(".done").read_bytes())==dict(
            config=info["config"],start=i*32,exit=0,sha=h)
        with np.load(path,allow_pickle=False) as f:
            chunks.append((f["trace"],f["truth"]))
    stats,truth=map(np.concatenate,zip(*chunks))
    return cfg,stats,truth,digest(encode(info))


def approval(fields,profile):
    f=fields
    active=np.isfinite(f["status"])
    assert active[:,0].all() and np.array_equal(active[:,1:],f["status"][:,:-1]<4)
    release=np.arange(12)*17.
    initial=f["register_ns"]+f["arm_ns"]
    reserved=(initial<=(release+64)*1e6)&(f["prebook"]>=0)
    status=np.where(reserved,3,4)
    applied=np.where(reserved,f["prebook"],-1)
    cutoff=(4 if profile=="cap4" else 17)
    limits=np.where(release==0,40,cutoff)*1e6
    w0=f["prepare_ns"]+f["init_ns"]+f["injected_ns"]
    w1=w0+f["plan_ns"]
    w2=w1+f["columns_ns"]+f["late_ns"]
    for i,(tag,usage) in enumerate((("g0",w0),("preview",w1),("primary",w2))):
        overhead=f[f"swap{i}_ns"]
        ok=(f[f"stage{i}"]+overhead<=0)&(usage+overhead<=limits)
        applied[ok]=f[tag][ok]
        status[ok]=2-i
    if profile=="ideal":
        applied=f["primary"]
        status[:]=0
    np.testing.assert_array_equal(f["status"][active],status[active])
    np.testing.assert_array_equal(f["action"][active],applied[active])
    np.testing.assert_array_equal(f["pair"][active]//7,f["primary"][active])
    if profile!="ideal":
        commit=f["committed_ns"][active & (status<4)]
        assert (commit<=0).all()
    for j in (1,2):
        assert (f[f"stage{j}"][active]>=f[f"stage{j-1}"][active]).all()
    if profile=="injected":
        assert (f["injected_ns"][:,0]==0).all()
        assert (np.nansum(f["injected_ns"],1)<=22e6).all()
    else:
        assert (f["injected_ns"][active]==0).all()
    return active,w2


def audit(cfg,x,y,raw,baseline):
    from p13_safequeue import issue_plan
    p=cfg["parents"]
    n=p*8
    names=cfg["methods"]
    profiles=cfg["profiles"]
    panel="VP" if profiles==["paced"] else cfg["panel"]
    assert y.shape==(n,len(names),len(profiles),200)
    truth=raw["labels"]
    reference=raw["ref"]
    reserved=x[:,0,0,0,cfg["fields"].index("prebook")].astype(int)
    assert np.all((reserved>=0)&(reserved<7))
    for i in range(n):
        h=raw["rx"][i].copy()
        h[177:]=np.nan
        register=issue_plan(h[:177],raw["committed"][i],raw["plan"][i],raw["gain"][i],reference[i])
        assert len(register)==12
        assert all(e.index==reserved[i] and e.issue==j*17 for j,e in enumerate(register))
    plan=truth[np.arange(n),reserved]
    assert replay(raw,np.repeat(reserved[:,None],12,axis=1),plan).all()
    baseline_error=rms(plan-reference)
    if "ideal" in profiles:
        assert baseline is not None
        refcfg,other,old,_=open_run(baseline)
        assert refcfg["input"]==cfg["input"] and refcfg["cut"]==200
        a=names.index("exact")
        b=refcfg["methods"].index("signed4_49")
        idx=profiles.index("ideal")
        np.testing.assert_array_equal(old[:,b,0],y[:,a,idx])
        np.testing.assert_array_equal(other[:,b,0,:,refcfg["fields"].index("action")],
                                      x[:,a,idx,:,cfg["fields"].index("action")])
    rows,latency=[],[]
    for j,method in enumerate(names):
        for k,profile in enumerate(profiles):
            stage=y[:,j,k]
            f={name:x[:,j,k,:,col] for col,name in enumerate(cfg["fields"])}
            active,elapsed=approval(f,profile)
            status=f["status"]
            np.testing.assert_array_equal(f["prebook"][active],
                                      np.broadcast_to(reserved[:,None],active.shape)[active])
            live=replay(raw,f["action"],stage)
            assert np.array_equal(~live,(status==4).any(1))
            protected=(status==3).any(1)
            for i in range(p):
                sl=slice(i*8,i*8+8)
                e=(stage[sl]-reference[sl])[live[sl]]
                code=status[sl]
                changed=((code>0)&(code<4)&(f["action"][sl]!=f["primary"][sl])).sum()
                rows.append((panel,profile,method,raw["parent"][8*i],i%4+1,
                    live[sl].sum(),rms(e).sum(),baseline_error[sl].mean(),
                    1000*np.max(abs(e),axis=1).sum(),active[sl].sum(),
                    *((code==tier).sum() for tier in range(5)),protected[sl].sum(),changed))
            if profile=="ideal":
                continue
            for phase in ("first","later","all"):
                ticks=np.arange(12)
                use=ticks==0 if phase=="first" else ticks>0 if phase=="later" else ticks>=0
                mask=active & use
                late=f["stage2"][mask]+f["swap2_ns"][mask]
                stats=dict(group=panel,profile=profile,model=method,phase=phase,scheduled=n*int(use.sum()),
                           attempted=int(mask.sum()),true_primary=int((status[mask]==0).sum()),
                           preview=int((status[mask]==1).sum()),g0=int((status[mask]==2).sum()),
                           prebook=int((status[mask]==3).sum()),none=int((status[mask]==4).sum()),
                           late=int((late>0.).sum()),streak=max(longest(row[use]>0) for row in status),
                           backlog_max=float(np.max(f["backlog_ns"][mask]))/1.e6,
                           reserve_p99=np.quantile(f["register_ns"][:,0],.99)/1.e6,
                           arm_p99=np.quantile(f["arm_ns"][:,0],.99)/1.e6,
                           submit_p99=np.quantile(f["submit_ns"][mask],.99)/1.e6,
                           swap_p99=np.quantile(f["swap_ns"][mask],.99)/1.e6,
                           **distribution(elapsed[mask]/1.e6,"compute"),
                           **distribution(1.+late/1.e6,"queue"))
                latency.append(stats)
    print(panel,"PASS",len(rows)*8,"paths +",n,"reserve-only paths",flush=True)
    return np.asarray(rows,dtype=ROW),latency


def report(rows):
    groups={}
    for z in rows:
        groups.setdefault((str(z["group"]),str(z["profile"]),str(z["model"])),[]).append(z)
    groups={k:np.array(v,dtype=ROW) for k,v in groups.items()}
    table,pairs=[],[]
    draws={}
    rng=np.random.default_rng(111217)
    for (panel,profile,method),group in groups.items():
        assert np.array_equal(group["parent"],np.arange(len(group))+(0 if panel=="Q" else 512))
        assert (group["finished"]+group["none"]==8).all()
        assert (group["n"]==sum(group[k] for k in ("primary","preview","g0","prebook","none"))).all()
        for task in range(5):
            use=group["task"]==task if task else group["task"]>0
            g=group[use]
            n=len(g)
            if n not in draws:
                sample=rng.integers(n,size=(10000,n))
                draws[n]=np.bincount((sample+np.arange(10000)[:,None]*n).ravel(),
                                       minlength=sample.size).reshape(-1,n)/n
            total=n*8
            done=int(g["finished"].sum())
            full=total==done
            table.append(dict(group=panel,profile=profile,model=method,task=task,parents=n,
                    histories=total,complete=done,tracking=g["loss"].mean()/8 if full else NA,
                    conditional=g["loss"].sum()/done if done else NA,
                    peak=g["peak"].mean()/8 if full else NA,reserve_only=g["reserve"].mean(),
                    **{k:int(g[k].sum()) for k in ("n","primary","preview","g0","prebook","none",
                                                      "protected","changed")}))
            references={"reserve":g["reserve"]}
            if method=="direction":
                ref=groups[panel,profile,"exact"][use]
                references["exact"]=np.where(ref["finished"]==8,ref["loss"]/8,np.nan)
            if profile not in ("ideal","paced"):
                references["ideal"]=groups[panel,"ideal",method][use]["loss"]/8
            for target,ref in references.items():
                if full and np.isfinite(ref).all():
                    v=g["loss"]/8-ref
                    avg=float(v.mean())
                    lo,hi=np.quantile(draws[n]@v,[.025,.975])
                    better=int((v<-1.e-7).sum())
                    worse=int((v>1.e-7).sum())
                else:
                    avg=lo=hi=better=worse=NA
                pairs.append(dict(group=panel,profile=profile,model=method,task=task,reference=target,
                                  parents=n,delta=avg,lo=lo,hi=hi,better=better,worse=worse))
    return table,pairs


def build(args):
    from p13_direction import DirectionEngine
    from p13_run import data,sim
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    sim._LIB=DirectionEngine(out/"build").lib.rollout
    all_rows,timing,metadata=[],[],[]
    for run in args.runs:
        cfg,x,y,h=get(run)
        # The published standalone launcher adds an alias for its warmup.
        # Queue replay never calls that launcher. Check byte identity of
        # the complete old source after removing just that alias.
        current=Path(__file__).with_name("p13_direction.py").read_bytes()
        recorded=cfg["code"]["p13_direction.py"]
        if digest(current)!=recorded:
            assert recorded=="a91cba6f9a7479dfb9fccea46646ef3c8ef3b87d0a1740178084956156994e51"
            assert digest(current.replace(b',"signed4_49":(4,True,True,False)',b''))==recorded
        path=args.q_done if cfg["panel"]=="Q" else sim.WORK/"validation.npz"
        assert cfg["input"]==sim.digest(path)
        assert cfg["code"]["p11_step.cpp"]==sim.digest(sim.SRC)
        raw=data(cfg["panel"],cfg["parents"],177,args.q_done)
        base=args.baseline/(cfg["panel"].lower()+"200")
        if cfg["parents"]==4 and cfg["profiles"]!=["paced"]:
            base=args.baseline/"vpilot"
        rows,times=audit(cfg,x,y,raw,base)
        all_rows.append(rows)
        timing.extend(times)
        metadata.append(dict(config=cfg,lock=h))
    p=np.concatenate(all_rows)
    table,pairs=report(p)
    buf=io.BytesIO()
    np.savez_compressed(buf,parents=p)
    files={}
    for name,payload in (("parents.npz",buf.getvalue()),("timing.csv",csv_bytes(timing)),
                         ("summary.csv",csv_bytes(table)),("pairs.csv",csv_bytes(pairs))):
        files[name]=digest(payload)
        atomic(out/(PREFIX+name),payload)
    atomic(out/(PREFIX+"receipt.json"),encode(dict(files=files,runs=metadata)))


def check(out):
    meta=json.loads((out/(PREFIX+"receipt.json")).read_bytes())
    for name,h in meta["files"].items():
        raw=(out/(PREFIX+name)).read_bytes()
        if name.endswith(".csv"):
            raw=raw.replace(b"\r\n",b"\n")
        assert digest(raw)==h
    def read(key):
        with (out/(PREFIX+key+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    with np.load(out/(PREFIX+"parents.npz"),allow_pickle=False) as f:
        parent=f["parents"]
    assert parent.dtype==ROW
    table,pairs=report(parent)
    for key,rows in (("summary",table),("pairs",pairs)):
        pub=read(key)
        assert len(rows)==len(pub)
        for a,b in zip(rows,pub):
            for col,val in a.items():
                if isinstance(val,str):
                    assert b[col]==val
                elif not np.isclose(float(b[col]),val,rtol=1.e-8,atol=1.e-8):
                    raise ValueError((key,col,val,b[col]))
    timing=read("timing")
    for r in timing:
        assert sum(int(r[k]) for k in ("true_primary","preview","g0","prebook","none"))==int(r["attempted"])
        if r["phase"]=="all":
            a=next(a for a in table if a["task"]==0 and
                   all(a[k]==r[k] for k in ("group","profile","model")))
            assert a["n"]==int(r["attempted"]) and a["primary"]==int(r["true_primary"])
        for k in ("compute","queue"):
            ordered=[float(r[k+"_"+v]) for v in ("p50","p95","p99","p999","max")]
            assert sorted(ordered)==ordered and min(ordered)>=0
    print("PASS",len(parent),"parent records,",len(table),"groups,",len(pairs),
          "paired contrasts,",len(timing),"timing rows.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",nargs="+",type=Path)
    cli.add_argument("--baseline",type=Path)
    cli.add_argument("--q-done",type=Path)
    cli.add_argument("--out",type=Path,default=ROOT/"results")
    cfg=cli.parse_args()
    if cfg.runs:
        build(cfg)
    check(cfg.out)
