"""Effect of providing an extra no-contact recording of the query motion.

Retrospective evaluation only: a perfectly paired trace is a distinct information condition.
"""
import numpy as np
from scipy.spatial import cKDTree

from core38 import write, signed, read, save, load, sha
from force38 import FOLDS, WORK, STORE, block, export_csv
from timing_records38 import ridge


def paired(data):
    ix = data["ref"]
    x = data["x"][~ix]
    base = data["x"][ix]
    np.testing.assert_allclose(x[...,:4],base[...,:4],atol=1.e-12,rtol=0.)
    return x,base


def compare(a,b):
    return np.stack((a[...,16:20]-b[...,16:20],a[...,20:24]-b[...,20:24],
                     a[...,12:16]-b[...,12:16]),-1)


def cue(a):
    return np.column_stack((a[:,-1,:4],a[:,-4,:4],a[:,-7,:4]))


def neighbors(ref,query,discard=None):
    # Match only by the already issued reference. The baseline is drawn from training references.
    mat = cue(ref)
    sd = mat.std(0).clip(1.e-5)
    indices = cKDTree(mat/sd).query(cue(query)/sd,k=48,workers=1)[1]
    if discard is not None:
        # Leave self out. This does not remove other windows of the calibration recording.
        assert len(indices)==len(ref)
        skip = indices==np.arange(len(indices))[:,None]
        ix = np.argsort(skip,axis=1,kind="stable")[:,:12]
        indices = np.take_along_axis(indices,ix,axis=1)
    else:
        indices = indices[:,:12]
    return np.concatenate([ref[part].mean(1) for part in np.array_split(indices,16)])


def features(x,base,setting,nearest):
    if setting=="raw":
        b = np.zeros_like(base)
    elif setting=="nearest":
        b = nearest
    else:
        shift = {"paired":0,"lag2":2,"lag6":6}[setting]
        b = base[:,np.maximum(0,np.arange(12)-shift)]
    z = compare(x,b)
    # Preset last-six average with more weight near the current time.
    w = np.exp(np.arange(-5,1)/3.)
    return np.einsum("t,ntij->nij",w/w.sum(),z[:,-6:])


def fits(train,test):
    a,base = paired(train)
    x,match = paired(test)
    ii = ~train["ref"]
    F = train["y"][ii,0]
    J = train["J"][ii]
    P = test["P"][~test["ref"]]
    tau = np.einsum("nca,nc->na",J,F)
    R,S = neighbors(base,a,True),neighbors(base,x)
    result = {}
    for mode in ["raw","nearest","paired","lag2","lag6"]:
        v = features(a,base,mode,R)
        w = features(x,match,mode,S)
        for obs,n in [("current",1),("mixed",3)]:
            left,right = v[...,:n],w[...,:n]
            key = mode+"_"+obs+"_"
            result[key+"direct"] = ridge(left.reshape(len(v),-1),F,right.reshape(len(w),-1),.01)
            independent = np.column_stack([ridge(left[:,j],tau[:,j],right[:,j],.02)for j in range(4)])
            result[key+"axis"] = np.einsum("bca,ba->bc",P,independent)
            # Constrain the intercept to zero for exact no-contact alignment by odd augmentation.
            L = left.reshape(-1,n)
            fitted = ridge(np.concatenate([L,-L]),np.r_[tau.ravel(),-tau.ravel()],
                           right.reshape(-1,n),.02).reshape(-1,4)
            result[key+"shared"] = np.einsum("bca,ba->bc",P,fitted)
    return result


def run():
    signature = {}
    for fold in FOLDS:
        train = block(fold,"train")
        # Labels, direction and timestamps are absent. Ref flags only pair the independent views.
        visible = load(WORK/(fold+"_validation.npz"),"x","ref","P")
        assert sha(WORK/(fold+"_validation.npz"))==read(WORK/"data.json")["files"][fold+"_validation.npz"]["sha"]
        y = fits(train,visible)
        f = WORK/("pair_"+fold+".npz")
        save(f,**y)
        source = {part:paired(dat)for part,dat in [("train",train),("validation",visible)]}
        maximum = {part:float(abs(a[...,:4]-b[...,:4]).max())for part,(a,b)in source.items()}
        signature[fold] = dict(sha=sha(f),command_error_rad=maximum,n=len(next(iter(y.values()))))
        print(fold,signature[fold],flush=True)
    write(WORK/"pairs.json",dict(files=signature,inputs=sha(WORK/"data.json"),code=signed(__file__)))


def report():
    rows = []
    meta = read(WORK/"pairs.json")
    for fold in FOLDS:
        data = block(fold,"validation")
        ix = ~data["ref"]
        rec = data["rec"][ix]
        f = WORK/("pair_"+fold+".npz")
        assert sha(f)==meta["files"][fold]["sha"]
        names = read(WORK/"data.json")["files"][fold+"_validation.npz"]["directions"]
        truth = data["y"][ix,0]
        for label,val in load(f).items():
            source,signal,model = label.split("_")
            for r in np.unique(rec):
                y,x = truth[rec==r],val[rec==r]
                err = np.linalg.norm(x-y,axis=1)
                active = np.linalg.norm(y,axis=1)>1.
                rows.append(dict(fold=fold,direction=names[r],condition=source,feature=signal,
                      model=model,n=len(y),rmse_N=float(np.sqrt((err**2).mean())),
                      active_N=float(np.sqrt((err[active]**2).mean())),mae_N=float(abs(x-y).mean()),
                      p95_N=float(np.quantile(err,.95))))
    export_csv("paired_force.csv",rows)
    print(len(rows))


if __name__=="__main__":
    run()
    report()
