"""Recompute matched frozen vs retrained public and excitation comparisons."""
import json,argparse,csv
from pathlib import Path
import numpy as np
from p26_score import ROOT,RES,sha
from p28_tables import put
from p21_score import compare
from p26_public_score import inputs


def receipt(key):
    f=RES/f"p28_{key}.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert sha(f)==m["sha"]
    for k,h in (m.get("code") or m["tag"]["code"]).items():assert sha(ROOT/"tools"/k)==h
    return m,np.load(f,allow_pickle=False)


def public(source,write):
    m,z=receipt("public")
    assert m["parent"]==sha(RES/"p27_public.json") and m["arms"]==["d","f","df","v","a","va"]
    assert len({q["tag"] for q in m["models"] if q["steps"]==1000})==396
    x=z["rmse"]
    assert x.shape==(430,6,3) and np.isfinite(x).all() and x.min()>=0
    for k,h in json.loads((RES/"p26_public_data.json").read_text())["sources"].items():
        assert sha(source/k)==h
    keys,lookup,groups=inputs(source)
    for name in ("p26_public_data","p27_public"):
        assert sha(RES/(name+".npz"))==json.loads((RES/(name+".json")).read_text())["sha"]
    old=np.load(RES/"p27_public.npz",allow_pickle=False)["metrics"]
    prior=np.load(RES/"p26_public_data.npz",allow_pickle=False)["scores"]
    rows=[];removal=[]
    for ds,split in sorted({v[:2] for v in keys}):
        ix=[i for i,k in enumerate(keys) if k[:2]==(ds,split)]
        u=x[ix];a=old[ix];full=a[:,:,0];direct=prior[ix,3,:,0]
        group=np.array([groups.get(keys[i],keys[i][-1]) for i in ix])
        info=dict(dataset=ds,split=split,unit={"ced":"sensor","emps":"mm"}.get(ds,"mrad"),
                  files=len(ix),groups=len(set(group)))
        v=u.mean((0,2))
        rows.append(dict(**info,full=full.mean(),direct=direct.mean(),**dict(zip(m["arms"],v)),
            df_interaction=v[2]-v[0]-v[1]+full.mean(),va_interaction=v[5]-v[3]-v[4]+full.mean()))
        for j,name in enumerate(m["arms"]):
            delta=u[:,j]-full
            leave=[delta[group!=g].mean() for g in set(group) if (group!=g).any()]
            removal.append(dict(**info,removed=name,change=delta.mean(),pct=100.*delta.mean()/full.mean(),
                frozen_change=(a[:,:,j+1]-full).mean(),worse_files=int((delta.mean(1)>0).sum()),
                worse_seeds=int((delta.mean(0)>0).sum()),leave_min=min(leave) if leave else "",
                leave_max=max(leave) if leave else ""))
    assert len(rows)==24 and len(removal)==144
    put("public_summary",rows,write);put("public_pairs",removal,write)


def waves(write):
    m,z=receipt("excitation")
    assert m["old"]==sha(RES/"p27_order.json") and not m["hardware"] and m["tag"]["test"]==28122102
    x=z["metrics"].astype(float);a=z["duty"]
    assert x.shape==(4,3,6,1024,5) and np.isfinite(x).all() and np.isin(x[...,2:],[0.,1.]).all()
    assert a.shape==(1024,6,2) and a.min()>=0 and a.max()<=1
    for k in ("travel","rms"):np.testing.assert_allclose(z[k],z[k][0,0],atol=1.e-9)
    rows=[];pairs=[]
    y=x.mean(1)
    for i,wave in enumerate(m["names"]+["old_orders","new_orders"]):
        s=[i] if i<6 else ([0,1] if i==6 else [2,3,4,5])
        t=y[:,s].mean(1);d=a[:,s].mean((0,1))
        for j,k in enumerate(m["models"]):
            dt,lag,time,limits,wrong=t[j].mean(0)
            rows.append(dict(wave=wave,model=k,parents=256,rms=z["rms"].mean(),travel=z["travel"].mean(),
                speed_active=d[0],accel_active=d[1],delay_mae=dt,lag_mae=lag,
                timing_correct=1.-time,limits_correct=1.-limits,all_correct=1.-wrong))
            comparisons=[(k,y[j,:2].mean(0),"old_orders")] if i==7 else []
            if j==2:comparisons.extend((k,t[z],m["models"][z]) for z in (0,1,3))
            for model,ref,label in comparisons:
                for c,metric in enumerate(("delay_mae","lag_mae","timing_error","limits_error","all_error")):
                    pairs.append(compare(wave,model,label,metric,t[j,:,c].reshape(256,4),ref[:,c].reshape(256,4)))
    put("excitation_summary",rows,write);put("excitation_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",type=Path,default=RES);cli.add_argument("--write",action="store_true")
    args=cli.parse_args();public(args.source,args.write);waves(args.write)
