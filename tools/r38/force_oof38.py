"""Cross-fit current-to-wrench transfer, excluding the entire target axis in the original training pool."""
import csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from core38 import sha, signed, read, write, load, save
from records38 import STORE,export_csv
from force38 import WORK, block, STEPS
from force_pair38 import cue, paired
from timing_records38 import ridge


def neighbors(x,bank,group,bank_group,leave):
    means = np.zeros_like(x[...,16:20])
    search = cue(bank)
    requests = cue(x)
    for k in (np.unique(group) if leave else [-1]):
        keep = (bank_group!=k) if leave else np.ones(len(bank),bool)
        mask = (group==k) if leave else np.ones(len(x),bool)
        # No validation normalization and no training-window neighbour in the same recording.
        u = search[keep]
        sd = u.std(0).clip(1.e-5)
        tree = cKDTree(u/sd)
        indices = tree.query(requests[mask]/sd,k=12,workers=1)[1]
        pool = bank[keep,:,16:20]
        means[mask] = np.concatenate([pool[j].mean(1)for j in np.array_split(indices,8)])
    return means


def prepare():
    # Only the original 48 labelled training records plus their 48 non-contact companions.
    b = block("seen","train")
    motion,base = paired(b)
    sel = ~b["ref"]
    index = b["rec"][sel]
    names = read(WORK/"data.json")["files"]["seen_train.npz"]["directions"]
    axes = np.array([names[j][6]for j in index])
    assert len(np.unique(index))==48
    for axis in "xyz":
        keep = axes!=axis
        tr,te = index[keep],index[~keep]
        assert not set(tr)&set(te) and len(np.unique(te))==16
        for train,flag in [(True,keep),(False,~keep)]:
            x,y = motion[flag],base[flag]
            key = "fit" if train else "eval"
            nearest = neighbors(x,base[keep],index[flag],tr,train)
            rng = np.random.default_rng([38095,ord(axis)])
            other = rng.integers(0,len(tr),size=len(x))
            if train:
                while (tr[other]==tr).any():
                    mask = tr[other]==tr
                    other[mask] = rng.integers(0,len(tr),mask.sum())
            wrong = base[keep][other,:,16:20]
            # Only earlier reference indices. Selection of a wrong motion never uses a target force.
            values = dict(no=x[...,16:20],match=x[...,16:20]-y[...,16:20],near=x[...,16:20]-nearest,
                          earlier=x[...,16:20]-y[:,np.maximum(0,np.arange(12)-6),16:20],
                          unrelated=x[...,16:20]-wrong,J=b["J"][sel][flag],P=b["P"][sel][flag],
                          group=index[flag])
            save(WORK/f"fold_{axis}_{key}.npz",**values)
        print(axis,"ready",len(tr),len(te),flush=True)


def slope(X,Y,Z,shared,zero):
    if shared:
        X,Y = X.reshape(-1,1),Y.reshape(-1,1)
    u = 0. if zero else X.mean(0)
    v = 0. if zero else Y.mean(0)
    gain = ((X-u)*(Y-v)).sum(0)/(1.02*((X-u)**2).sum(0)+1.e-8)
    return v+(Z-u)*gain


def run():
    data = block("seen","train")
    use = ~data["ref"]
    samples = data["rec"][use]
    code = read(WORK/"data.json")["files"]["seen_train.npz"]["directions"]
    axes = np.array([code[j][6]for j in samples])
    meta = dict(source=signed(__file__),input=sha(WORK/"data.json"),prediction={})
    for axis in "xyz":
        A,B = (load(WORK/f"fold_{axis}_{k}.npz")for k in ["fit","eval"])
        np.testing.assert_array_equal(A["group"],samples[axes!=axis])
        np.testing.assert_array_equal(B["group"],samples[axes==axis])
        # The other force records never enter the fits.
        F = data["y"][use][axes!=axis,0]
        tau = np.einsum("nca,nc->na",A["J"],F)
        static = A["J"].mean(0)
        fix = np.linalg.solve(static@static.T+.035**2*np.eye(3),static)
        out = {}
        for setting in ("no","match","near","earlier","unrelated"):
            for width in (1,6):
                w = np.exp(np.arange(1-width,1)/3.)
                mean = lambda p:np.einsum("t,ntc->nc",w/w.sum(),p[setting][:,-width:])
                x,y = mean(A),mean(B)
                key = f"{setting}_{width}_"
                out[key+"direct"] = ridge(x,F,y,.01)
                for shared in (False,True):
                    for zero in (False,True):
                        m = ("shared"if shared else "axis")+("_zero"if zero else "_affine")
                        t = slope(x,tau,y,shared,zero)
                        out[key+m] = np.einsum("nca,na->nc",B["P"],t)
                out[key+"fixed_pose"] = slope(x,F@static,y,True,True)@fix.T
        f = WORK/f"force_oof_{axis}.npz"
        save(f,**out)
        meta["prediction"][axis] = sha(f)
    write(WORK/"oof.json",meta)


def report():
    a = block("seen","train")
    meta = read(WORK/"oof.json")
    directions = read(WORK/"data.json")["files"]["seen_train.npz"]["directions"]
    result = []
    for axis in "xyz":
        f = WORK/f"force_oof_{axis}.npz"
        assert sha(f)==meta["prediction"][axis]
        ids = load(WORK/f"fold_{axis}_eval.npz","group")["group"]
        loc = (~a["ref"]) & np.isin(a["rec"],np.unique(ids))
        np.testing.assert_array_equal(ids,a["rec"][loc])
        F = a["y"][loc]
        for key,pred in load(f).items():
            source,width,method = key.split("_",2)
            for k in np.unique(ids):
                y = F[ids==k]
                z = pred[ids==k]
                assert directions[k][6]==axis
                d = np.linalg.norm(z[:,None]-y,axis=-1)
                active = np.linalg.norm(y[:,0],axis=-1)>1.
                result.append(dict(axis=axis,direction=directions[k],record=int(k),windows=len(d),reference=source,
                    length=width,method=method,rmse_N=float(np.sqrt(np.mean(d[:,0]**2))),
                    p95_N=float(np.quantile(d[:,0],.95)),one_later_N=float(np.sqrt(np.mean(d[:,1]**2))),
                    six_later_N=float(np.sqrt(np.mean(d[:,2]**2))),
                    active_N=float(np.sqrt(np.mean(d[active,0]**2)))if active.any()else ""))
    assert len(result)==2880
    export_csv("force_oof.csv",result)
    print("record comparisons",len(result),flush=True)
    rows = []
    for key in sorted(set((r["reference"],r["length"],r["method"])for r in result)):
        group = [r for r in result if (r["reference"],r["length"],r["method"])==key]
        assert len(group)==48
        means = {k:float(np.mean([v[k]for v in group]))for k in ("rmse_N","p95_N","one_later_N","six_later_N")}
        means.update({axis+"_N":float(np.mean([v["rmse_N"]for v in group if v["axis"]==axis]))for axis in "xyz"})
        rows.append(dict(reference=key[0],length=key[1],method=key[2],**means))
    export_csv("force_oof_summary.csv",rows)


if __name__=="__main__":
    prepare()
    run()
    report()
