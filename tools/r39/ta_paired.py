"""Reconcile two clocks and both burden denominators for UZ1. Read-only development diagnostics."""
from pathlib import Path
import json
import csv
import numpy as np
from mx_flow import DIR,verify
from mx_ubbranch import POP,tag,pairs
from mx_ujgrade import POP as SYNC, ALL, get
from dx_contactctl import joint_contact,DRY
from zs_basis import matrix

def paired():
    rows=[]
    gap=0.
    for r,i in POP:
        name=tag(r,i);d,ix=pairs(verify(DIR/"ubbranch"/name))
        sel=np.flatnonzero(d["role"]==1)
        if not len(sel):continue
        with np.load(verify(DIR/"ucswap"/name)/"impact.npz")as f: forecasts=f["delta"][:,3,6:]
        with np.load(verify(DIR/"vdmain"/name)/"live.npz")as f: scores=f["y"]
        for a,j in zip(forecasts,sel,strict=True):
            h=d["h"][j];rep=d["rep"][j]
            stored=d["stored"][j]
            y=d["true"][[ix[j],j],6:].copy()
            full=scores[h,2*rep,[1,0],16:]
            recon=y.copy()
            recon[:,:12]=np.sqrt((33*stored+31*y[:,:12]**2)/64)
            gap=max(gap,float(np.max(abs(recon-full))))
            rows.append((r,i,y,full,a))
    assert gap<1.e-8 and len(rows)==833
    ix=np.array([i for _,i,*_ in rows]);alerts=np.stack([v[-1] for v in rows])>DRY
    table=[]
    for name,pos in (("tail_rms",2),("whole_rms",3)):
        y=np.stack([v[pos] for v in rows])
        inc=y[:,1]-y[:,0]
        for group,sel in (("all",ix>=0),("seen",ix%4<2),("unseen",ix%4>=2)):
            for level in (0.,.05):
                hit=inc[sel]>level*y[sel,0]+DRY
                alarm=alerts[sel]
                pair=hit.any(1);warn=alarm.any(1)
                table.append(dict(reference=name,group=group,level=level,pairs=len(hit),
                    parents=len({(r,i)for (r,i,*_),keep in zip(rows,sel)if keep}),
                    increased=int(pair.sum()),channels=int(hit.sum()),any_alarm_on_event=int((warn&pair).sum()),
                    event_localized=int((hit&alarm).any(1).sum()),channels_localized=int((hit&alarm).sum()),
                    channels_warned=int(alarm.sum()),false_ordinary_alarm_pairs=int((warn&~pair).sum())if not level else "",
                    joint1=int(hit[:,::6].any(1).sum()),joint6=int(hit[:,5::6].any(1).sum()),
                    rms_i_mA=float(np.where(hit[:,:6],inc[sel,:6],0.).max()*1.e3),
                    rms_t_mNm=float(np.where(hit[:,6:12],inc[sel,6:12],0.).max()*1.e3)))
    return table,gap

def screen():
    data=[get(r,i) for r,i in SYNC]
    y=np.stack([x["y"] for x in data]);hold=y[:,:,:1]
    q=joint_contact(y,hold);delta=y[...,16:]-hold[...,16:]
    S=q["joint"];assert len(y)==144 and y.shape[1:]==(12,11,40)
    task=q["task"];rms=(delta[...,:12]<=DRY).all(-1);peaks=(delta[...,12:]<=DRY).all(-1)
    assert np.array_equal(task&rms&peaks,S)
    rows=[]
    for k in (*ALL,"one_policy_oracle","per_cell_oracle"):
        def count(m):
            if k=="one_policy_oracle":return int(m.all(1).any(-1).sum())
            if k=="per_cell_oracle":return int(m.any(-1).all(1).sum())
            return int(m[:,:,ALL.index(k)].all(1).sum())
        d=dict(method=k,parents=len(y),force=count(q["force"]),task=count(task),
               task_rms=count(task&rms),task_peak=count(task&peaks),joint=count(S),
               large=count(S&((hold[...,1]-y[...,1])>.01)))
        for j in range(6):
            allowed=np.arange(24)%6!=j
            d["without_J"+str(j+1)]=count(task&(delta[...,allowed]<=DRY).all(-1))
        rows.append(d)
    assert rows[ALL.index("coarse")]["joint"]==15
    assert rows[ALL.index("double")]["joint"]==15
    assert rows[ALL.index("tiny")]["joint"]==16
    return rows

def geometry():
    """In this experiment only the normal component exists. Cross-check all real scored Jacobians."""
    arm=[];stamp=[];parents=set()
    for r,i in POP:
        with np.load(verify(DIR/"vdmain"/tag(r,i))/"live.npz")as z:
            a=z["J"][...,2,:]
            assert a.shape==(3,4,5,64,6)and np.isfinite(a).all()
            arm.append(abs(a).max((0,1,2,3)))
            stamp.extend(z["touch"].ravel());parents.add((r,i))
    x=np.stack(arm)
    assert x[:,0].max()==0. and len(parents)==144
    return dict(parents=len(parents),trials=len(stamp),samples=len(stamp)*64,
                max_m_per_rad=x.max(0).tolist(),first_touch_ms=np.percentile(stamp,[0,5,50,95,100]).tolist())

def main(folder=None):
    tab,gap=paired();gates=screen();geo=geometry();print(json.dumps(geo))
    basis=matrix()[:,12:].reshape(39,6,48)
    times=[int(np.where(basis[:,:,k:].any((1,2)))[0][0]+25)for k in (0,18)]
    assert times==[30,40]
    print(json.dumps(dict(gap=gap,earliest=times,tail=tab[0],tail_5=tab[1],full=tab[6],full_5=tab[7])))
    print(json.dumps([g for g in gates if g["method"]in("coarse","tiny","one_policy_oracle","per_cell_oracle")]))
    if folder:
        with (Path(folder)/'ta_geometry.json').open('x')as f:json.dump(geo,f,indent=2);f.write('\n')
        for label,rows in (("risk",tab),("feasible",gates)):
            path=Path(folder)/("ta_"+label+".csv")
            import io
            f=io.StringIO()
            out=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");out.writeheader();out.writerows(rows)
            if path.exists():assert path.read_text()==f.getvalue()
            else:path.write_text(f.getvalue())
if __name__=="__main__":
    import sys
    main(*sys.argv[1:])
