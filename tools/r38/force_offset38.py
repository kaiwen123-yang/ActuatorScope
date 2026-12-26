"""Separate per-joint offsets, paired prior calibration and time alignment, with fixed axis folds."""
from pathlib import Path
import csv
import numpy as np

from core38 import read,write,sha,signed,save,load
from force38 import WORK, block, STORE, export_csv
from force_pair38 import paired
from force_oof38 import slope

CONDITIONS = ["raw","per_joint_intercept","free_mean","free_median","start24","record_mean",
              "swapped","opposite","matched","matched_intercept","last_only"]


def panel(part):
    data = block("seen",part)
    a,b = paired(data)
    nonref = ~data["ref"]
    group = data["rec"][nonref]
    index = read(WORK/"data.json")["files"][f"seen_{part}.npz"]["directions"]
    direction = np.array([index[g] for g in group])
    info = dict(index=group,axis=np.array([s[6]for s in direction]),direction=direction,
                J=data["J"][nonref],P=data["P"][nonref],i=a[...,16:20],i0=b[...,16:20])
    return info,data["y"][nonref,0]


def weighted(x):
    w = np.exp(np.arange(-5,1)/3.)
    return np.einsum("t,ntc->nc",w/w.sum(),x[:,-6:])


def variants(d,mean,median):
    x,r = weighted(d["i"]),weighted(d["i0"])
    ans = dict(raw=x,per_joint_intercept=x,free_mean=x-mean,free_median=x-median,
               matched=x-r,matched_intercept=x-r,last_only=d["i"][:,-1]-d["i0"][:,-1])
    for k in ("start24","record_mean","swapped","opposite"):
        ans[k] = np.zeros_like(x)
    # Complete reference motion is prior calibration, never an observed sensor stream of the contact trial.
    for j in np.unique(d["index"]):
        mask = d["index"]==j
        n = int(mask.sum())
        f = r[mask]
        direction = d["direction"][mask][0]
        opp = direction[:-5]+"plus" if direction.endswith("minus") else direction[:-4]+"minus"
        other = r[d["direction"]==opp].mean(0)
        assert np.isfinite(other).all()
        ans["start24"][mask] = x[mask]-f[:24].mean(0)
        ans["record_mean"][mask] = x[mask]-f.mean(0)
        ans["swapped"][mask] = x[mask]-np.roll(f,n//2,axis=0)
        ans["opposite"][mask] = x[mask]-other
    return ans


def subset(d,ix):
    return {k:v[ix]for k,v in d.items()}


def run():
    a,y = panel("train")
    b,_ = panel("validation")
    meta = {}
    shifts = {}
    for axis in "xyz":
        keep = a["axis"]!=axis
        fit = subset(a,keep)
        tau = np.einsum("nca,nc->na",fit["J"],y[keep])
        ref = weighted(fit["i0"])
        args = [ref.mean(0),np.median(ref,axis=0)]
        X = variants(fit,*args)
        # R10 adds a 1e-8 denominator floor to the shared slope. R9's standardized
        # scalar ridge has the same 2% shrinkage but no additive floor.
        S = 1.02*np.sum(X["matched"]**2)
        shifts[axis] = float((S+1.e-8)/S)
        for part,panel_in in [("training_oof",a),("validation",b)]:
            v = subset(panel_in,panel_in["axis"]==axis)
            W = variants(v,*args)
            ans = {}
            for k in CONDITIONS:
                p,q = X[k],W[k]
                if k in ("per_joint_intercept","matched_intercept"):
                    guess = slope(p-p.mean(0),tau-tau.mean(0),q-p.mean(0),True,True)+tau.mean(0)
                else:
                    guess = slope(p,tau,q,True,True)
                ans[k] = np.einsum("nca,na->nc",v["P"],guess)
            filename = WORK/f"offset_{axis}_{part}.npz"
            save(filename,**ans)
            meta[filename.name] = sha(filename)
    write(WORK/"offset.json",dict(code=signed(__file__),inputs=sha(WORK/"data.json"),files=meta,r9_factor=shifts))


def report():
    rows = []
    checks = read(WORK/"offset.json")
    for part,src in [("training_oof","train"),("validation","validation")]:
        a,truth = panel(src)
        for axis in "xyz":
            v = subset(a,a["axis"]==axis)
            y = truth[a["axis"]==axis]
            f = WORK/f"offset_{axis}_{part}.npz"
            assert checks["files"][f.name]==sha(f)
            preds = load(f)
            if src=="train":
                old = load(WORK/f"force_oof_{axis}.npz")
                np.testing.assert_allclose(old["match_6_shared_zero"],preds["matched"],atol=2e-12,rtol=0.)
                np.testing.assert_allclose(old["no_6_shared_zero"],preds["raw"],atol=2e-12,rtol=0.)
            else:
                old = load(WORK/f"pair_{axis}.npz")
                np.testing.assert_allclose(old["paired_current_shared"],preds["matched"]*checks["r9_factor"][axis],
                                           atol=2e-12,rtol=0.)
            for k,x in preds.items():
                err = np.linalg.norm(x-y,axis=1)
                for j in np.unique(v["index"]):
                    mask = v["index"]==j
                    rows.append(dict(panel=part,axis=axis,direction=v["direction"][mask][0],
                        record=int(j),n=int(mask.sum()),condition=k,
                        rmse_N=float(np.sqrt(np.mean(err[mask]**2))),mean_N=float(err[mask].mean())))
    export_csv("force_offset.csv",rows)
    assert len(rows)==54*len(CONDITIONS)
    for p in ("training_oof","validation"):
        print(p)
        for k in CONDITIONS:
            z = [v for v in rows if v["panel"]==p and v["condition"]==k]
            c = [v for v in rows if v["panel"]==p and v["condition"]=="matched"]
            print(k,round(np.mean([v["rmse_N"]for v in z]),4),sum(v["rmse_N"]>r["rmse_N"] for v,r in zip(z,c)))


if __name__=="__main__":
    run()
    report()
