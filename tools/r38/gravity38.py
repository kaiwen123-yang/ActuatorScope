"""Can gravity loads supply the current scale for an independently measured, unseen force axis?"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import numpy as np
from core38 import D,sha,read,write,save,load,signed
from records38 import PUBLIC,check_public,STORE,export_csv
from force38 import WORK,jacobian,block
from force_offset38 import weighted
from force_pair38 import paired
from timing_records38 import ridge

TEMP=STORE/"gravity"
TEMP.mkdir(exist_ok=True)
FORM=("raw","free_mean","free_gravity","free_motion")
LAMBDA=(.01,.035,.07)
CHOSEN=("force_unlabeled","weight","motor_condition","force_sensor")


def inventory():
    entries=check_public()
    found={}
    for k,h in entries.items():
        path=Path(k)
        if not k.startswith("NAD/data/") or path.parts[2] not in CHOSEN:
            continue
        group,task,part=path.parts[2:5]
        assert part in ("train","validation") and path.suffix==".csv"
        found[k]=h
    assert len(found)==315 and len(set(found.values()))==306
    grouped=defaultdict(list)
    for k,h in found.items():
        grouped[h].append(Path(k).parts[2:5])
    for files in grouped.values():
        assert len({v[2]for v in files})==1
        if len(files)>1:
            assert {v[1]for v in files}=={"pick_place_empty"}
            assert {v[0]for v in files}=={"motor_condition","force_unlabeled"}
    return found


def data(index):
    outputs=[]
    audit=[]
    duplicated={digest for name,digest in index.items() if "/force_unlabeled/" in name}
    for k,digest in sorted(index.items()):
        g,family,part=Path(k).parts[2:5]
        if g=="force_sensor":
            continue
        with (PUBLIC/k).open(encoding="utf-8-sig") as f:
            labels=[s.strip() for s in next(csv.reader(f))]
            values=np.loadtxt(f,delimiter=",")
        assert np.isfinite(values).all()
        fields=lambda s:values[:,[labels.index(s+str(a))for a in range(1,5)]]
        q,v,i=fields("pos"),fields("vel"),fields("current")*.001
        stamp=values[:,labels.index("timestamp")]
        F=values[:,[labels.index("force_"+s)for s in "xyz"]]
        assert np.all(F[:,:2]==-999.) and (g!="force_unlabeled" or (F[:,2]==-999.).all())
        assert np.all(np.diff(stamp)>0.)
        known=F[:,2]!=-999.
        if known.any():
            assert np.all(F[known,2]<0.) and len(np.unique(F[known,2]))==1
        ignore=(g=="motor_condition" and digest in duplicated)
        audit.append(dict(group=g,part=part,family=family,rows=len(values),tagged=int(known.sum()),
                    repeat=int(ignore),median_ms=float(1000*np.median(np.diff(stamp))),
                    current_rms_A=float(np.sqrt(np.square(i).mean())),
                    angle_motion_mrad=float(1000*np.sqrt(np.square(np.diff(q,axis=0)).mean()))))
        if ignore:
            continue
        # Causal current filter. For gravity calibration use six rows entirely within a held segment.
        idx=np.arange(5,len(i))[:,None]+np.arange(-5,1)
        full=known[idx].all(1)
        x=dict(part=part,group=g,task=family,q=q[5:],v=v[5:],i=weighted(i[idx]),
               force=F[5:,2],known=full,raw=int(known.sum()),identity=digest)
        outputs.append(x)
    assert len(outputs)==198 and len(audit)==207
    return outputs,audit


def stack(records):
    return {k:np.concatenate([r[k]for r in records])for k in ("q","v","i","force","known")}


def pose(v,motion):
    angles=np.cumsum(v["q"][:,1:],axis=1)
    x=np.column_stack([np.cos(angles),np.sin(angles)])
    if motion:
        velocity=v["v"]
        x=np.column_stack((x,velocity,np.tanh(velocity/.07),velocity*abs(velocity)))
    return x


def baseline(v,bank):
    ans={"raw":np.zeros_like(v["i"]),"free_mean":np.broadcast_to(bank["i"].mean(0),v["i"].shape)}
    for motion,k in ((False,"free_gravity"),(True,"free_motion")):
        ans[k]=ridge(pose(bank,motion),bank["i"],pose(v,motion),.02)
    return ans


def project(J,torque,damping):
    return np.linalg.solve(J@J.transpose(0,2,1)+damping**2*np.eye(3),
        (J@torque[:,:,None]))[:,:,0]


def fit(x,target):
    return float(np.sum(target*x)/(1.02*np.sum(x*x)+1.e-8))


def panel(part):
    data=block("seen",part)
    a,b=paired(data)
    src=read(WORK/"data.json")["files"][f"seen_{part}.npz"]
    key=data["rec"][~data["ref"]]
    labels=np.array([src["directions"][k] for k in key])
    shared=dict(index=key,direction=labels,axis=np.array([s[6]for s in labels]))
    def unpack(x):
        q=x[:,-1,8:12]
        return dict(**shared,q=q,v=x[:,-1,12:16],i=weighted(x[...,16:20]),J=jacobian(q))
    return unpack(a),unpack(b),data["y"][~data["ref"],0]


def run():
    index=inventory()
    records,inventory_rows=data(index)
    export_csv("gravity_inputs.csv",inventory_rows)
    free=stack([r for r in records if r["part"]=="train" and r["group"]=="force_unlabeled"])
    payload=stack([r for r in records if r["part"]=="train" and r["group"]=="weight" and r["raw"]])
    x=payload["known"]
    design=jacobian(payload["q"][x])[:,2]*payload["force"][x,None]
    np.testing.assert_array_equal(design[:,0],np.zeros(len(design)))
    bias=baseline(payload,free)
    coef={k:fit((payload["i"]-bias[k])[x,1:],design[:,1:]) for k in FORM}
    assert np.isfinite(list(coef.values())).all()
    # None of these scalars has consumed an F/T observation.
    stage=dict(program=signed(__file__),free=len(free["i"]),gravity=len(design),coefficient=coef)
    write(TEMP/"prior.json",stage)
    checks={}
    # Sanity test on weight validation and non-duplicated motor records; not contact sensor measurements.
    vertical=[]
    for j,v in enumerate(records):
        if v["part"]!="validation" or v["group"]=="force_unlabeled":
            continue
        b=baseline(v,free)
        for k in FORM:
            est=project(jacobian(v["q"]),(v["i"]-b[k])*coef[k],.035)
            mask=v["known"]
            vertical.append(dict(index=j,group=v["group"],task=v["task"],condition=k,n=len(est),
                held=int(mask.sum()),z_rmse_N=np.sqrt(np.mean((est[mask,2]-v["force"][mask])**2)) if mask.any() else "",
                predicted_norm_N=np.linalg.norm(est,axis=1).mean()))
    export_csv("gravity_vertical.csv",vertical)
    aa,ar,truth=panel("train")
    contact_free=baseline(aa,free)
    for axis in "xyz":
        keep=aa["axis"]!=axis
        assert len(np.unique(aa["index"][keep]))==32
        tau=np.einsum("nca,nc->na",aa["J"][keep],truth[keep])
        paired_slope=fit((aa["i"]-ar["i"])[keep],tau)
        offset=ar["i"][keep].mean(0)
        fixed_slope=fit(aa["i"][keep]-offset,tau)
        scales={k:fit((aa["i"]-contact_free[k])[keep],tau)for k in FORM}
        for source in ("train","validation"):
            a,b,_=panel(source)
            take=a["axis"]==axis
            assert len(np.unique(a["index"][take]))==(16 if source=="train" else 2)
            predicts={}
            for data_name,info in [("contact",a),("empty",b)]:
                offsets=baseline(info,free)
                j=info["J"][take]
                current=info["i"][take]
                torque={"contact_mean":fixed_slope*(current-offset)}
                # The matching trajectory is not an independent zero-contact query of itself.
                if data_name=="contact":
                    torque["contact_pair"]=paired_slope*(current-b["i"][take])
                    torque["gravity_pair"]=coef["raw"]*(current-b["i"][take])
                for k in FORM:
                    diff=current-offsets[k][take]
                    torque["gravity_"+k]=coef[k]*diff
                    torque["sensor_"+k]=scales[k]*diff
                    torque["equal_"+k]=.5*(coef[k]+scales[k])*diff
                for method,z in torque.items():
                    for damping in LAMBDA:
                        force=project(j,z,damping)
                        predicts[f"{data_name}_{method}_{int(1000*damping):02d}"]=force
                predicts[data_name+"_zero_35"]=np.zeros((len(j),3))
            f=TEMP/f"pending_{source}_{axis}.npz"
            save(f,**predicts)
            checks[f.name]=sha(f)
    write(TEMP/"locked.json",dict(stage=sha(TEMP/"prior.json"),commit=sha(WORK/"data.json"),files=checks))
    print("locked",len(checks),stage)


def report():
    locked=read(TEMP/"locked.json")
    assert locked["stage"]==sha(TEMP/"prior.json") and locked["commit"]==sha(WORK/"data.json")
    results=[]
    for part,panel_name in [("train","training_oof"),("validation","validation")]:
        a,_,force=panel(part)
        for axis in "xyz":
            key=f"pending_{part}_{axis}.npz"
            assert sha(TEMP/key)==locked["files"][key]
            pred=load(TEMP/key)
            old=load(WORK/f"offset_{axis}_{panel_name}.npz")
            for k,l in [("contact_contact_mean_35","free_mean"),("contact_contact_pair_35","matched"),
                        ("contact_sensor_raw_35","raw")]:
                np.testing.assert_allclose(pred[k],old[l],atol=2.e-12,rtol=0.)
            cols=a["axis"]==axis
            idx=a["index"][cols]
            for rec in np.unique(idx):
                mask=idx==rec
                vals=force[cols][mask]
                name=a["direction"][cols][mask][0]
                for k,v in pred.items():
                    source,method=k.split("_",1)
                    method,damping=method.rsplit("_",1)
                    y=v[mask]
                    error=y-vals
                    size=np.linalg.norm(y,axis=1)
                    results.append(dict(panel=panel_name,axis=axis,direction=name,record=int(rec),signal=source,
                        method=method,damping_mm=int(damping),windows=len(y),magnitude_N=size.mean(),
                        above_N=(size>1.).mean(),rmse_N=np.sqrt(np.square(error).sum(1).mean())if source=="contact" else ""))
    export_csv("gravity.csv",results)
    for label in ("training_oof","validation"):
        for method in sorted(set(x["method"]for x in results)):
            sel=[x for x in results if x["panel"]==label and x["method"]==method and x["damping_mm"]==35]
            contact=[r["rmse_N"]for r in sel if r["signal"]=="contact"]
            reference=[r["above_N"]for r in sel if r["signal"]=="empty"]
            assert len(contact)==(48 if label=="training_oof" else 6)
            print(label,method,round(np.mean(contact),5),round(max(contact),5),
                  round(np.mean(reference),5) if reference else "-")
    print("verified",len(results))


if __name__=="__main__":
    run()
    report()
