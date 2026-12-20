"""Full P19 release audit. Run on Windows, Linux or local WSL; no fitting."""
import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

import numpy as np
import p19_bench as b
import p19_release as release
from p19_inputs import paths,visible,verified,check_key

OUT=b.OUT
SPLITS=tuple(b.SEEDS)
METRICS=("solver","feedback","upgrade","reference")


def dump(name,rows,write):
    buffer=io.StringIO()
    w=csv.DictWriter(buffer,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(x,".10g") if isinstance(x,(float,np.floating)) else x
                    for k,x in row.items()})
    target=OUT/("p19_"+name+".csv")
    if write:
        target.write_bytes(buffer.getvalue().encode())
    with target.open(encoding="utf8",newline="") as stream:
        ref=list(csv.DictReader(stream))
    assert len(rows)==len(ref)
    for actual,old in zip(rows,ref):
        assert set(actual)==set(old)
        for k,x in actual.items():
            if isinstance(x,(float,np.floating)):
                assert np.isclose(float(old[k]),x,rtol=1e-8,atol=1e-10),(name,k,x,old[k])
            else:
                assert str(x)==old[k],(name,k,x,old[k])


def shape_signature(d):
    h=hashlib.sha256()
    for key in ("u","plan","ref","gain"):
        h.update(np.ascontiguousarray(d[key]).tobytes())
    return h.hexdigest()


def audit_group(root,split,first,seen,paired):
    folder,receipt=paths(root,split,first)
    assert receipt["identity"]==release.spec(split,first)
    x,t,c=[verified(folder,receipt,k) for k in ("inputs","labels","check")]
    check_key(x["key"],split,first)
    np.testing.assert_array_equal(t["key"],x["key"])
    assert all(np.isfinite(v).all() for tree in (x,t,c) for v in tree.values())
    assert int(t["rksteps"].item())==64
    n=8*b.BLOCK
    y,cut,h,p,ext=[t[k] for k in ("y","cut","h","params","external")]
    assert y.shape==(n,7,200,6) and h.shape==(n,240,6)
    assert not ((p[:,8]==2)&(p[:,9]==1)).any()
    assert np.ptp(x["plan"].reshape(-1,8,7,200),axis=1).max()==0
    assert np.ptp(x["gain"].reshape(-1,8,7),axis=1).max()==0
    assert np.ptp(ext.reshape(-1,8,440),axis=1).max()==0
    assert np.ptp(x["u"].reshape(-1,4,240),axis=1).max()==0
    np.testing.assert_array_equal(np.sort(x["u"][0::8],axis=1),np.sort(x["u"][4::8],axis=1))
    np.testing.assert_array_equal(x["u"][0::8,-12:],x["u"][4::8,-12:])
    np.testing.assert_array_equal(p.reshape(-1,2,4,16)[:,0],p.reshape(-1,2,4,16)[:,1])
    one=p[3::4]!=p[::4]
    assert np.all(one.sum(1)==1)
    assert np.array_equal(one.argmax(1),np.array([7,10,11,12])[t["category"][::4,1]])
    np.testing.assert_array_equal(h[:,-1,4],cut[:,2])
    np.testing.assert_array_equal(y[:,:,-1,4],t["terminal"][:,:,2])
    np.testing.assert_array_equal(y[:,:,1:,1],y[:,:,:-1,4])
    np.testing.assert_array_equal(y[:,:,0,1],np.repeat(cut[:,2,None],7,axis=1))
    # Check the same-history prefix up to the first possible command effect.
    change=(x["plan"]!=x["plan"][:,:1]) | (x["gain"]!=x["gain"][:,:1])[:,:,None]
    first_diff=np.where(change.any(2),change.argmax(2),200)
    limit=first_diff+p[:,7,None]
    early=np.arange(200)<limit[:,:,None]
    assert not np.any(np.any(y!=y[:,:1],axis=-1)&early)
    # Post-tick balance uses the integral of torque, not its first sample.
    speed=np.concatenate([np.broadcast_to(cut[:,None,3,None],(n,7,1)),y[...,5]],axis=2)
    residual=np.diff(speed,axis=2)*p[:,4,None,None]*1000-t["mean_shaft"]+ext[:,None,240:]
    worst=float(abs(residual).max())
    assert worst<1e-9
    for k,z in b.sensors(dict(u=x["u"],key=x["key"]),dict(h=h)).items():
        np.testing.assert_array_equal(x[k],z)
    views=[visible(x,name)["rx"] for name in b.VIEWS]
    np.testing.assert_array_equal(views[0][:,:,[0,1,2,4,5,6]],views[1][:,:,[0,1,2,4,5,6]])
    assert np.all(x["fresh"][:,4].sum(1)==59)
    sid=split if split!="stress" else "stress_ref"
    for i in range(0,n,8):
        sig=shape_signature({k:v[i:i+8] for k,v in x.items()})
        token=(sid,first+i//8)
        assert seen.setdefault(sig,token)==token,"reused command across parents"
    if split.startswith("stress"):
        fields=[x[k] for k in ("u","plan","ref","gain","fresh","age","key")]
        fields+=[p,ext,t["mech"][:,[0,1,3]]]
        ident=hashlib.sha256(b"".join(a.tobytes() for a in fields)).hexdigest()
        assert paired.setdefault(first,ident)==ident and np.all(t["mech"][:,2]==(3 if split=="stress" else 0))
    target=x["ref"][:,None]
    price=1000*np.sqrt(np.mean((y[...,4]-target)**2,axis=2))
    effect=y[:,1:]-y[:,:1]
    def rms(v):
        return np.sqrt(np.mean(v*v,axis=(1,2)))
    data=dict(task=t["category"][:,0],which=t["category"][:,1],load=t["category"][:,2],
        firmware=(p[:,8]*4+p[:,9]).astype(int),law=t["mech"][:,2].astype(int),
        drive=x["key"][:,3],count=x["fresh"][:,0].sum(1),
        anchor=price[:,0],regret=price[:,0]-price.min(1),margin=np.ptp(price,axis=1),
        best=price.argmin(1),angle=1000*rms(effect[...,4]),torque=rms(effect[...,3]),
        current=rms(effect[...,2]),sat=t["flags"][...,0].mean((1,2)),
        speed=t["flags"][...,1].mean((1,2)),accel=t["flags"][...,2].mean((1,2)),
        shaft=rms(y[...,3]),proxy=rms(.5994*y[...,2]-y[...,3]),external=np.abs(ext).max(1),
        peak=np.max(abs(y[...,3]),axis=(1,2)),qpeak=np.max(abs(y[...,4]),axis=(1,2)))
    for name in METRICS:
        for k in ("dq","di","dtau","regret","changed"):
            a=c[name+"_"+k]
            assert a.shape==(n,1 if k in ("regret","changed") else 7)
            data[name+"_"+k]=a
    return data,dict(split=split,first=first,inputs=receipt["inputs"],labels=receipt["labels"],
        check=receipt["check"],peak_balance_Nm=worst,bytes=sum((folder/k).stat().st_size
            for k in ("labels.mat","inputs.mat","check.mat","done.json")))


def summarize(d,g,sel):
    def avg(k):
        return float(d[k][sel].mean())
    return dict(group=g,histories=int(sel.sum()),branches=int(sel.sum())*7,
        distinct_parents=len(np.unique(np.flatnonzero(sel)//8)),mean_fresh_240=avg("count"),
        anchor_rms_mrad=avg("anchor"),anchor_regret_mrad=avg("regret"),
        gap_gt_1=int((d["margin"][sel]>1).sum()),gap_zero=int((d["margin"][sel]<1e-9).sum()),
        action_delta_mrad=avg("angle"),action_delta_A=avg("current"),action_delta_Nm=avg("torque"),
        shaft_rms_Nm=avg("shaft"),drive_as_shaft_error_Nm=avg("proxy"),
        clipped=avg("sat"),speed_clip=avg("speed"),accel_clip=avg("accel"),
        max_abs_shaft_Nm=d["peak"][sel].max(),max_abs_q_rad=d["qpeak"][sel].max())


def convergence(d,group,tag):
    dq,di,dt,regret,change=[d[tag+"_"+k] for k in ("dq","di","dtau","regret","changed")]
    return dict(group=group,pair=tag,branches=dq.size,histories=len(dq),
        q_median_mrad=np.median(dq),q95_mrad=np.quantile(dq,.95),q99_mrad=np.quantile(dq,.99),
        q_max_mrad=dq.max(),i_max_A=di.max(),shaft_max_Nm=dt.max(),q_above=int((dq>.1).sum()),
        flagged=int(((dq>.1)|(di>.01)|(dt>.01)).sum()),changed=int(change.sum()),
        max_regret_mrad=regret.max(),costly_changes=int((regret>.1).sum()))


def run(root,write):
    seen,paired={},{}
    rows,converge,inventory,records=[],[],[],[]
    for split in SPLITS:
        fields=[]
        for first in range(0,b.SEEDS[split][1],b.BLOCK):
            data,meta=audit_group(root,split,first,seen,paired)
            fields.append(data)
            inventory.append(meta)
        d={k:np.concatenate([v[k] for v in fields]) for k in fields[0]}
        records.append(d)
        for k in ("which","load"):
            tab=Counter(zip(d["task"][::8],d["firmware"][::8],d[k][::8]))
            assert len(tab)==128 and len(set(tab.values()))==1
        rows.append(summarize(d,split,d["task"]>0))
        for i in range(4):
            rows.append(summarize(d,split+"_T"+str(i+1),d["task"]==i+1))
            rows.append(summarize(d,split+"_"+b.DRIVES[i],d["drive"]==i))
        for i in np.unique(d["law"]):
            rows.append(summarize(d,split+"_friction"+str(i),d["law"]==i))
        for k in METRICS:
            converge.append(convergence(d,split,k))
        print("PASS",split,len(d["task"]),flush=True)
    assert len(seen)==1536 and len(paired)==8 and len(inventory)==56
    all_rows={k:np.concatenate([d[k] for d in records]) for k in records[0]}
    for k in METRICS:
        converge.append(convergence(all_rows,"all",k))
    dump("manifest",inventory,write)
    dump("population",rows,write)
    dump("convergence",converge,write)
    print("PASS 1536 parents, 56 shards, 100352 branches, 5 views; max balance",
          max(m["peak_balance_Nm"] for m in inventory), "Nm")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    run(args.root,args.write)
