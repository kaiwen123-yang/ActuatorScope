"""Read back this development batch. Test geometry, mass labels, model inputs and public splits."""
import argparse
from pathlib import Path
import csv
import numpy as np
from support_franka39 import Panda, GRID, read_raw, enrich, masks, extract, records, evaluate
from support_public39 import design, calibrate
from support_forward39 import trigger
from arm_stopping39 import Kinematics
import wholearm39 as learned


def rows(path):
    with path.open()as f:
        return list(csv.DictReader(f))


def geometry(public, assets, out):
    p=Panda(assets/"panda.xml")
    trials=list(read_raw(public))
    raw,mass,_=records(public)
    for j,(value,record,times) in enumerate(trials):
        assert int(round(value*1000))==mass[j]
        a=enrich(p,record)
        g=trigger(a)
        assert g>=0
        assert trigger({k:v[:g+1] for k,v in a.items()})==g
        for k,name in enumerate(("low","top")):
            b=extract(p,a,dict(masks(a))[name])
            for z,y in zip(("q","gap","tau"),raw[j,k]):
                np.testing.assert_allclose(b[z],y,atol=1.e-10)
            q=b["q"]
            h=1.e-6
            J=p.read(q,.3)[1]
            # Independent numerical Jacobian including the tool offset.
            basis=np.eye(7)
            diff=np.stack([(p.read(q+h*v,.3)[0]-p.read(q-h*v,.3)[0])/(2*h) for v in basis],1)
            np.testing.assert_allclose(J,diff,atol=1.e-8,rtol=0)
    a=rows(out/"support_mass.csv")
    for j,name in enumerate(("low","top")):
        for r in evaluate(raw,mass,(str(j+1),)):
            if r["inputs"]!="all":
                continue
            ref=[x for x in a if x["stage"]==name and x["fold"]=="mass"
                 and x["method"]=="all" and int(x["held"])==r["held_g"]]
            assert len(ref)==1
            np.testing.assert_allclose(r["mae_g"],float(ref[0]["mae_g"]),atol=1.e-8)
    # Check the force and moment sign convention on a constructed known vector.
    z=np.array([0.2,-.8,9.7])
    r=np.array([.03,-.02,.15])
    params=np.r_[.43,.43*r,np.zeros(6)]
    np.testing.assert_allclose(design(z)@params,np.r_[z*.43,np.cross(r,z*.43)])
    for a,b in zip(calibrate(assets/"fts_measurements.csv"),rows(out/"arm_wrench.csv"),strict=True):
        np.testing.assert_allclose(a["force_rms"],float(b["force_rms"]))
    print("NAD 30 files, 60 Jacobians, 10 mass folds, causal trigger, FTS OK")


def replay(kin, old, target, geom, d, seed):
    # Independent CPU forward readback of held-out predictions.
    num=len(learned.METHODS)
    q=np.broadcast_to(old,(num,*old.shape)).copy()
    result=[]
    for j in range(4):
        batch=np.concatenate([learned.inputs(q[k],target[:,j:j+5],geom[:,j])[6*k:6*k+6]
                              for k in range(num)])
        x=np.where(d["scale"]>1.e-7, np.clip((batch-d["mean"])/np.maximum(d["scale"],1.e-7),-6,6),0.)
        if seed==0:
            est=x@d["arr_0"]
        else:
            for i in (0,2):
                x=x@d["arr_"+str(i)]+d["arr_"+str(i+1)]
                x=x/(1+np.exp(-x))
            est=x@d["arr_4"]+d["arr_5"]
        point=target[None,:,4+j]+(est[:,:,0]+d["bias"]).reshape(num,6,len(old)).transpose(0,2,1)/1000
        result.append(point)
        q=np.concatenate([q[:,:,1:],point[:,:,None,:]],axis=2)
    return np.stack(result,axis=2)


def piper(h, primary, probe, out):
    kin=Kinematics(h)
    a,counts=learned.read(h,kin)
    active=a["part"]=="validation"
    assert active.sum()==5059
    groups=sorted(set(a["family"][active]))
    assert len(groups)==11
    worst=0.
    for path,name in [(primary,"wholearm_scores"),(probe,"wholearm_probe")]:
        if path==probe:
            learned.METHODS=learned.PROBE
        checks=rows(out/(name+".csv"))
        assert len(checks)==726
        for group in groups:
            ix=active&(a["family"]==group)
            old,goal,geom,truth=[a[k][ix] for k in ("old","goal","features","truth")]
            for seed in (0,*learned.SEEDS):
                with np.load(path/f"{group}_{seed}.npz",allow_pickle=False) as d:
                    pred=d["pred"]
                    copy=replay(kin,old,goal,geom,d,seed)
                    worst=max(worst,abs(pred-copy).max())
                    # Recursive float32 rounding with sign functions can magnify
                    # differences near zero. Check the first step independently.
                    np.testing.assert_allclose(pred[:,:,0],copy[:,:,0],rtol=0.,atol=2.e-7)
                    for k,m in enumerate(learned.METHODS):
                        if m=="local" and path==probe:
                            with np.load(primary/f"{group}_{seed}.npz",allow_pickle=False) as ref:
                                np.testing.assert_allclose(ref["pred"][0],pred[k],rtol=0.,atol=2.e-7)
                        label=("ridge_" if seed==0 else "mlp_")+m
                        recs=list(learned.score(kin,group,a["label"][ix][0],label,seed,pred[k],truth,a["dt"][ix]))
                        ref=[x for x in checks if x["family"]==group and x["model"]==label and int(x["seed"])==seed]
                        for v,row in zip(recs,ref,strict=True):
                            for metric in ("joint_rms_mrad","tcp_rms_mm","tcp_p95_mm","rotation_rms_mrad"):
                                np.testing.assert_allclose(v[metric],float(row[metric]),atol=1.e-9,rtol=1.e-10)
    print("All 88 saved groups re-scored. Max CPU trajectory difference in rad",worst)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("public","assets","h","primary","probe","out"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    for s,n in {"support_geometry":78,"support_mass":7700,"support_torque":130,
                "support_forward":320,"support_events":12,"arm_wrench":12,
                "arm_dual":55,"arm_matched":36,"support_contact":162}.items():
        assert len(rows(a.out/(s+".csv")))==n,s
    geometry(a.public,a.assets,a.out)
    piper(a.h,a.primary,a.probe,a.out)
