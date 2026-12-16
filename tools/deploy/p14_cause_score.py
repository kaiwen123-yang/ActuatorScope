"""AS-P14C. Decompose realized RMS on identical HM prefixes; NumPy-only checks."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np

from study import digest, encode, csv_bytes, atomic

ROOT=Path(__file__).resolve().parents[2]
BASE="p14_cause_"
NAMES=("gn","signed","consensus","bridge","anchor","plain","fixed","rnn")
TOL=1.e-8


def read(root,stage):
    p=root/stage
    cfg=json.loads((p/"manifest.json").read_bytes())
    lock=json.loads((p/"final.json").read_bytes())
    assert cfg["names"]==list(NAMES) and cfg["root"]==13121652 and cfg["seed"]==5101
    assert lock["config"]==digest(encode(cfg)) and lock["finished"]==1024
    assert lock["exit"]==0 and lock["status"]=="complete" and len(lock["outputs"])==32
    parts=[]
    for i,h in enumerate(lock["outputs"]):
        file=p/f"part_{i*32:04d}.npz"
        assert digest(file.read_bytes())==h
        assert json.loads(file.with_suffix(".done").read_bytes())==dict(
            config=lock["config"],begin=i*32,exit=0,sha=h)
        with np.load(file,allow_pickle=False) as f:
            parts.append({name:f[name] for name in f.files})
    d={k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
    if stage=="common":
        assert digest((p/"gn_q.npy").read_bytes())==lock["gn_q"]["sha"]
        np.testing.assert_array_equal(np.load(p/"gn_q.npy",allow_pickle=False),d["cost"])
    return d,dict(config=cfg,lock=digest(encode(lock)),nodes=int(d["counts"].sum()))


def derive(root):
    first,a=read(root,"first")
    chain,b=read(root,"prefix")
    candidates,c=read(root,"common")
    for key in ("input","code","names","seed","root","cut"):
        assert a["config"][key]==b["config"][key]==c["config"][key]
    N=1024
    rows=np.arange(N)
    k=np.arange(12)
    actions=first["observed"].astype(int)
    control=actions//7
    group=first["groups"]
    # C_k uses the original neural actions up to but not including k, then
    # switches to a GN policy which sees only this branch's own experience.
    curve=chain["cost"]
    assert curve.shape==(N,8,13)
    np.testing.assert_array_equal(curve[:,:,1],first["cost"])
    np.testing.assert_array_equal(curve[:,:,-1],first["original"])
    np.testing.assert_array_equal(curve[:,:,0],np.repeat(curve[:,0,:1],8,1))
    np.testing.assert_array_equal(curve[:,0],np.repeat(curve[:,0,:1],13,1))
    # GN action at each *neural* prefix, not the baseline GN trajectory.
    proposal=chain["policy"].reshape(N,8,13,12)[:,:,:12]
    current=np.diagonal(proposal,axis1=2,axis2=3).astype(int)//7
    actual=group[rows[:,None,None],k,control]
    local=group[rows[:,None,None],k,current]
    differs=actual!=local
    change=np.diff(curve,axis=-1)
    np.testing.assert_array_equal(change[~differs],0.)
    np.testing.assert_allclose(change.sum(-1),first["original"]-curve[:,:,0],rtol=0,atol=1.e-11)
    shared=actual==actual[:,:1]
    # After the first effective split, never compare a proposal conditioned
    # on neural telemetry against Q values conditioned on GN telemetry.
    same_before=np.concatenate([np.ones_like(shared[:,:,:1]),np.logical_and.accumulate(
        shared[:,:,:-1],axis=-1)],axis=-1)
    first_split=same_before & ~shared
    assert np.all(first_split.sum(-1)<=1)
    np.testing.assert_array_equal(first_split, same_before & differs)
    q=candidates["cost"]
    gn=curve[:,0,0]
    own_q=q[rows[:,None],k,control[:,0]]
    np.testing.assert_array_equal(own_q,np.repeat(gn[:,None],12,1))
    for j in range(7):
        np.testing.assert_array_equal(q[:,:,j],q[rows[:,None],k,group[:,:,j]])
    intervention=q[rows[:,None,None],k,control]-gn[:,None,None]
    np.testing.assert_allclose(intervention[same_before],change[same_before],rtol=0,atol=1.e-10)
    # Four combinations of the two committed 17+183 ms plans.
    x=actions[:,:,0]
    ix=rows[:,None]
    full=first["joint"]
    cgg=full[ix,x[:,:1]]
    cng=full[ix,x//7*7+x[:,:1]%7]
    cgn=full[ix,x[:,:1]//7*7+x%7]
    cnn=full[ix,x]
    np.testing.assert_array_equal(cng[shared[:,:,0]],np.broadcast_to(cgg,cnn.shape)[shared[:,:,0]])
    report=dict(curve=curve,local_changed=differs,first_split=first_split,
                first_pair_diff=(x!=x[:,:1]),first_index_diff=(x//7!=x[:,:1]//7),
                cgg=cgg,cng=cng,cgn=cgn,cnn=cnn,
                oracle_gap=gn[:,None]-q.min(-1),
                range_q=np.ptp(q,axis=-1),
                distinct=np.sum(group==np.arange(7),axis=-1))
    return report,dict(first=a,prefix=b,common=c)


def weight(n):
    z=np.random.default_rng(111217).integers(n,size=(10000,n))
    return np.bincount((z+n*np.arange(len(z))[:,None]).ravel(),
                       minlength=n*len(z)).reshape(len(z),n)/n


def estimates(v,w):
    parent=np.asarray(v).reshape(len(w[0]),8,-1).mean(1)
    q=w@parent
    lo,hi=np.quantile(q,[.025,.975],axis=0)
    avg=parent.mean(0)
    loo=(parent.sum(0)-parent)/(len(parent)-1)
    tails=np.sort(parent,axis=0)[-int(np.ceil(.05*len(parent))):].mean(0)
    return [dict(delta=avg[k],low=lo[k],high=hi[k],
                 improved=int((parent[:,k]<-TOL).sum()),worse=int((parent[:,k]>TOL).sum()),
                 tied=int((abs(parent[:,k])<=TOL).sum()),worst5_delta=tails[k],
                 worst_parent_delta=parent[:,k].max(),leave1_low=loo[:,k].min(),
                 leave1_high=loo[:,k].max()) for k in range(parent.shape[1])]


def summary(d):
    weights={n:weight(n) for n in (32,128)}
    effects,steps,oracle,comparisons=[],[],[],[]
    for task in range(5):
        keep=np.arange(1024)//8%4==task-1 if task else np.ones(1024,bool)
        n=int(keep.sum())//8
        w=weights[n]
        common=dict(task=task,parents=n,histories=n*8)
        qgap=d["oracle_gap"][keep]
        assert (qgap>=-TOL).all()
        for k,stat in enumerate(estimates(qgap,w)):
            oracle.append(dict(**common,tick=k,time_ms=k*17,slots=7*n*8,
                distinct=int(d["distinct"][keep,k].sum()),suboptimal=int((qgap[:,k]>TOL).sum()),
                above_001=int((qgap[:,k]>.001).sum()),max_gain=qgap[:,k].max(),
                mean_range=d["range_q"][keep,k].mean(),**stat))
        for j,name in enumerate(NAMES[1:],1):
            row=dict(**common,method=name)
            c=d["curve"][keep,j]
            gn=c[:,0]
            delta=np.diff(c,axis=1)
            split=d["first_split"][keep,j]
            changed=d["local_changed"][keep,j]
            first=(delta*split).sum(1)
            ever=split.any(1)
            np.testing.assert_array_equal(split[:,0],changed[:,0])
            g=d["cgg"][keep,0]
            a,b,ab=[d[k][keep,j] for k in ("cng","cgn","cnn")]
            shared=dict(first_pair_changed=int(d["first_pair_diff"][keep,j].sum()),
                        first_index_changed=int(d["first_index_diff"][keep,j].sum()),
                        first_action_changed=int(changed[:,0].sum()),any_split=int(ever.sum()))
            contrasts=dict(
                once=ab-g, first_only_fixed_tail=a-g, tail_only_fixed_head=b-g,
                interaction=ab-a-b+g,
                first_average=.5*(a-g+ab-b), tail_average=.5*(b-g+ab-a),
                first_replan=c[:,1]-gn, later=c[:,-1]-c[:,1],
                prefix3=c[:,3]-gn, prefix6=c[:,6]-gn,
                ticks_1_2=c[:,3]-c[:,1], ticks_3_5=c[:,6]-c[:,3],
                ticks_6_11=c[:,-1]-c[:,6], first_effective_change=first,
                after_effective_change=c[:,-1]-gn-first,
                all=c[:,-1]-gn, replan_minus_once=(c[:,1]-gn)-(ab-g),
                closed_minus_once=(c[:,-1]-gn)-(ab-g))
            np.testing.assert_allclose(contrasts["first_average"]+contrasts["tail_average"],
                                       contrasts["once"],atol=1.e-12,rtol=0.)
            values=np.stack(list(contrasts.values()),axis=1)
            for (key,v),stat in zip(contrasts.items(),estimates(values,w),strict=True):
                effects.append(dict(**row,contrast=key,**shared,**stat,
                    positive_segments=int((v>TOL).sum()),negative_segments=int((v<-TOL).sum()),
                    above_001=int((v>.001).sum()),below_m001=int((v<-.001).sum()),
                    gain_mass=np.maximum(-v,0.).mean(),loss_mass=np.maximum(v,0.).mean()))
            for k,stat in enumerate(estimates(delta,w)):
                v=delta[:,k]
                good=v<-TOL
                bad=v>TOL
                gone=split[:,k]
                now=changed[:,k]
                steps.append(dict(**row,tick=k,time_ms=k*17,**stat,
                    prior_rms=c[:,k].mean(),next_rms=c[:,k+1].mean(),
                    changed=int(now.sum()),first_split=int(gone.sum()),
                    improved_segments=int(good.sum()),worse_segments=int(bad.sum()),
                    changed_mean=v[now].mean() if now.any() else "NA",
                    wrong_if_changed=int((bad&now).sum())/int(now.sum()) if now.any() else "NA",
                    first_split_sum_per_history=(v*gone).mean(),
                    gain_mass=np.maximum(-v,0.).mean(),loss_mass=np.maximum(v,0.).mean()))
            if name!="bridge":
                bridge=d["curve"][keep,NAMES.index("bridge")]
                paired=dict(prefix1=bridge[:,1]-c[:,1],prefix3=bridge[:,3]-c[:,3],
                            prefix6=bridge[:,6]-c[:,6],full=bridge[:,12]-c[:,12],
                            later=(bridge[:,12]-bridge[:,1])-(c[:,12]-c[:,1]))
                for label,stat in zip(paired,estimates(np.stack(list(paired.values()),1),w),strict=True):
                    comparisons.append(dict(**common,method="bridge",against=name,
                                            contrast=label,**stat))
    return dict(effects=effects,steps=steps,oracle=oracle,comparisons=comparisons)


def build(source,out):
    out.mkdir(exist_ok=True,parents=True)
    d,archive=derive(source)
    tables=summary(d)
    buf=io.BytesIO()
    np.savez_compressed(buf,**d)
    files={"stats.npz":buf.getvalue()}
    files.update({k+".csv":csv_bytes(a) for k,a in tables.items()})
    for k,value in files.items():
        atomic(out/(BASE+k),value)
    atomic(out/(BASE+"receipt.json"),encode(dict(runs=archive,
            outputs={k:digest(v) for k,v in files.items()})))


def validate(out):
    receipt=json.loads((out/(BASE+"receipt.json")).read_bytes())
    for name,value in receipt["outputs"].items():
        raw=(out/(BASE+name)).read_bytes()
        if name.endswith(".csv"):
            raw=raw.replace(b"\r\n",b"\n")
        assert digest(raw)==value
    with np.load(out/(BASE+"stats.npz"),allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    assert d["curve"].shape==(1024,8,13) and np.isfinite(d["curve"]).all()
    assert d["oracle_gap"].shape==(1024,12)
    np.testing.assert_array_equal(np.diff(d["curve"],axis=-1)[~d["local_changed"]],0.)
    np.testing.assert_allclose(np.diff(d["curve"],axis=-1).sum(-1),
                               d["curve"][:,:,-1]-d["curve"][:,:,0],atol=1.e-11,rtol=0.)
    old=ROOT/"results/p13_roll_stats.npz"
    if old.exists():
        with np.load(old,allow_pickle=False) as prev:
            assert prev["HM_names"].tolist()==list(NAMES)
            np.testing.assert_array_equal(prev["HM_rms"],d["curve"][:,:,-1])
    results=summary(d)
    for table,expected in results.items():
        with (out/(BASE+table+".csv")).open(encoding="utf8") as f:
            archive=list(csv.DictReader(f))
        assert len(archive)==len(expected)
        for row,values in zip(archive,expected):
            assert set(row)==set(values)
            for k,v in values.items():
                if isinstance(v,str):
                    assert row[k]==v
                elif not np.isclose(float(row[k]),v,rtol=1.e-8,atol=1.e-9):
                    raise ValueError((table,k,row[k],v))
    print("PASS", {k:len(v) for k,v in results.items()},"summaries and 8192 telescope identities.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    opts=parser.parse_args()
    if opts.source:
        build(opts.source,opts.out)
    validate(opts.out)
