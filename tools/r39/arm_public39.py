"""Measured external grids (no test splits) and held-mass NAD train-only comparison."""
import argparse
import csv
from pathlib import Path
import numpy as np
from arm_stopping39 import ridge, sha, table

REV = "cbfbcb35c0257297bb479ff371fc110b95f3ef3e"
GRID = {
    "UR5": ("3de63c38b4338a1fb23437a9c6ecb7e0441a9e132fc055544619b8c580f767c0",1000,6),
    "WAM": ("f013c0ce152cffb5f529e747681457d359a9869c46fdbb4f4e1eefb8234835ad",216,7),
}


def laser_rows(folder):
    for name,(digest,n,dof) in GRID.items():
        path=folder/(name+".csv")
        assert sha(path)==digest
        data=np.genfromtxt(path,delimiter=",",names=True,encoding="utf-8")
        assert len(data)==n and len(data.dtype.names)==7+dof
        assert np.isfinite(data.view(float)).all()
        target=np.stack([data[a+"_t"] for a in "xyz"],axis=1)
        err=np.stack([data[a+"_dif"] for a in "xyz"],axis=1)
        norm=np.linalg.norm(err,axis=1)
        yield dict(robot=name,points=n,axes=dof,mean_mm=norm.mean(),median_mm=np.median(norm),
                   p95_mm=np.percentile(norm,95),max_mm=norm.max(),
                   unique_target_mm=len(np.unique(target.round(3),axis=0)),
                   sha256=digest,revision=REV)


def records(pub, phase=0, shift=0):
    folder=pub/"NAD/data/franka/lift_hold/train"
    checks={a.split()[1]:a.split()[0]for a in (pub/"SHA256SUMS").read_text().splitlines()}
    files=sorted(folder.glob("*.csv"))
    assert len(files)==30
    y=[];features=[];stats=[]
    for f in files:
        assert checks[f.relative_to(pub).as_posix()]==sha(f)
        with f.open() as stream:
            raw=list(csv.DictReader(stream))
        t=np.array([float(r["timestamp"]) for r in raw])
        assert (np.diff(t)>=0).all()
        def channels(prefix):
            return np.array([[float(r[prefix+str(i)]) for i in range(1,8)] for r in raw])
        # No synthetic force, estimated external torque, trial ID or future pose in inputs.
        q,m,tau=(channels(k)for k in ("pos","motor_pos","tau"))
        u=channels("cmd_pos")
        moments=[]
        for begin,stop in [(2500,3500),(7000,7600),(12750,13750)]:
            query=(np.arange(begin,stop,20)+phase+(shift if begin!=12750 else 0))/1000
            k=np.searchsorted(t,query,side="right")-1
            assert k[0]>=0 and (t[k]<=query).all() and max(query-t[k])<.075
            moments.append(np.stack([np.median(x[k],axis=0) for x in (q,m-q,tau)]))
        features.append(moments)
        y.append(int(f.stem.split("_")[0]))
        stats.append([len(t),np.sum(np.all(np.diff(q,axis=0)==0,axis=1)),
                      np.max(abs(q-u)),np.median(np.diff(t))])
    return np.asarray(features),np.array(y),np.asarray(stats)


def evaluate(x,mass, selections=("1","12","123","2","3","13","23")):
    # Windows fixed in advance of the comparison. No aligned motion or shared command assumed.
    for selection in selections:
        f=x[:,[int(k)-1 for k in selection]]
        for cols,kind in [((0,),"pose"),((1,),"angle_gap"),((2,),"torque"),
                          ((0,1),"pose_gap"),((0,2),"pose_torque"),((0,1,2),"all")]:
            a=f[:,:,list(cols),:].reshape(len(x),-1)
            for value in np.unique(mass):
                test=mass==value
                assert test.sum()==6
                pred=ridge(a[~test],mass[~test],a[test])
                err=pred-value
                yield dict(windows=selection,inputs=kind,held_g=value,n=6,mean_hat_g=pred.mean(),
                           mae_g=abs(err).mean(),median_g=np.median(abs(err)),
                           rms_g=np.sqrt(np.mean(err**2)),max_abs_g=max(abs(err)),
                           training_mean_mae_g=abs(mass[~test].mean()-value))


def torque_readout(x,mass):
    # Is motor-link deflection an independent source of evidence from measured torque?
    for j in range(7):
        for value in np.unique(mass):
            tr=mass!=value
            gap=x[:,:,1,j]
            tau=x[:,:,2,j]
            X=np.c_[gap[tr].ravel(),np.ones(tr.sum()*x.shape[1])]
            w=np.linalg.lstsq(X,tau[tr].ravel(),rcond=None)[0]
            err=tau[~tr]-w[0]*gap[~tr]-w[1]
            yield dict(axis=j+1,held_g=value,slope_Nm_rad=w[0],bias_Nm=w[1],
                       test_rms_Nm=np.sqrt(np.mean(err**2)),test_range_Nm=np.ptp(tau[~tr]))


def run(public,laser,out):
    g=list(laser_rows(laser))
    table(out,"arm_laser.csv",g)
    print("laser",[(r["robot"],r["points"],r["mean_mm"], r["p95_mm"]) for r in g])
    x,y,stats=records(public)
    print("franka",stats[:,:2].sum(0),np.percentile(stats[:,2],[0,50,100]))
    calib=list(torque_readout(x,y))
    table(out,"arm_franka_twist.csv",calib)
    results=list(evaluate(x,y))
    table(out,"arm_franka_mass.csv",results)
    sensitivity=[]
    for shift in (-400,-200,0,200,400):
        for phase in (0,5,10,15):
            features,ref,_=records(public, phase=phase, shift=shift)
            np.testing.assert_array_equal(ref,y)
            sensitivity.extend(dict(shift_ms=shift,phase_ms=phase,**item)
                               for item in evaluate(features,ref,("1","2")))
    table(out,"arm_franka_time.csv",sensitivity)
    for key in dict.fromkeys(r["inputs"] for r in results):
        print(key,[round(float(np.mean([v["mae_g"]for v in results
                     if v["windows"]==n and v["inputs"]==key])),2) for n in ("1","12","123","2","3","13","23")])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("public","laser","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    assert __debug__
    run(a.public,a.laser,a.out)
