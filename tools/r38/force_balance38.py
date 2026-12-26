"""Exploratory OMX residual-observer test on the original developer folds only."""
from pathlib import Path
import sys
import numpy as np
from core38 import read, write, signed, sha, save, load
from force38 import FOLDS, WORK, STEPS, jacobian, block, export_csv, STORE
from timing_records38 import ridge

KINDS = ("current","combined","error","short","last","no_free","fixed_pose","coupled","white","no_prior")


def channels(x):
    # Four joints: goal, goal increment, pose, velocity, current, error, pose change, current change.
    q,v = x[...,8:12],x[...,12:16]
    s = np.cumsum(q[...,1:],axis=-1)
    comp = np.concatenate([np.ones_like(q[...,:1]),np.sin(s),np.cos(s),v,np.tanh(v/.1),
                           x[...,24:28]],-1)
    base = np.concatenate([x[...,16:20],x[...,20:24]],-1)
    return comp,base,jacobian(q.reshape(-1,4)).reshape(*q.shape[:-1],3,4)


def calibration(train,query):
    a,b,J = channels(train["x"])
    c,d,K = channels(query["x"])
    unforced = train["ref"]
    # Each historical row is causal. Fit free motion on the training references alone.
    xx,yy = a[unforced,-1],b[unforced,-1]
    nominal = lambda z:ridge(xx,yy,z.reshape(-1,z.shape[-1]),.015).reshape(*z.shape[:-1],8)
    mean,ref = nominal(a[:,-1:])[:,0],nominal(c)
    z = b[:,-1]-mean
    # A virtual moment convention at the nominal geometry, no ground-truth joint-torque labels.
    f = train["y"][:,0]
    tau = np.einsum("nca,nc->na",J[:,-1],f)
    return z,d-ref,b[:,-1],d,tau,f,J[:,-1],K


def infer(tag,values):
    z,r,b,d,tau,f,J,K = values
    active = np.arange(8)
    if tag=="current":
        active = active[:4]
    if tag=="error":
        active = active[4:]
    if tag=="no_free":
        avg = b.mean(0)
        z,r = b-avg,d-avg
    if tag=="fixed_pose":
        J = np.broadcast_to(J.mean(0),J.shape)
        K = np.broadcast_to(J.mean(0),K.shape)
        tau = np.einsum("nca,nc->na",J,f)
    z,r = z[:,active],r[:,:,active]
    # Fit the forward motor response; the force direction is never an input at prediction.
    joint = active%4
    coef = np.zeros((len(active),4))
    if tag=="coupled":
        coef = np.linalg.solve(tau.T@tau+.01*len(z)*np.eye(4),tau.T@z).T
    else:
        v = tau[:,joint]
        coef[np.arange(len(active)),joint] = (v*z).sum(0)/((v*v).sum(0)+.0001*len(z))
    residual = z-tau@coef.T
    variance = residual.T@residual/len(z)
    diagonal = np.diag(np.diag(variance))
    R = (.85*variance+.15*diagonal) if tag!="white" else diagonal
    whitener = np.linalg.inv(np.linalg.cholesky(R+1e-10*np.eye(len(R))))
    weights = whitener@coef
    n,h,_ = r.shape
    past = (1 if tag=="last" else 3 if tag=="short" else 8)
    # Sum of weighted residual terms plus isotropic ridge. The time weights sum to one.
    taper = np.exp(np.arange(1-past,1)/3.)
    taper /= taper.sum()
    H = np.einsum("mc,btjc->btmj",weights,K[:,-past:],optimize=True)
    y = r[:,-past:]@whitener.T
    lhs = np.einsum("btmc,btmk,t->bck",H,H,taper,optimize=True)
    rhs = np.einsum("btmc,btm,t->bc",H,y,taper,optimize=True)
    reg = 1.e-8 if tag=="no_prior" else 1./4.
    inv = lhs+reg*np.eye(3)
    estimate = np.linalg.solve(inv,rhs[...,None])[...,0]
    normal = np.max(abs((inv@estimate[...,None])[...,0]-rhs))
    assert np.isfinite(estimate).all() and normal<1e-6
    return estimate,np.linalg.eigvalsh(lhs),normal


def run():
    out,summary = [],{}
    for fold in FOLDS:
        train = block(fold,"train")
        visible = block(fold,"validation",False)
        values = calibration(train,visible)
        pred = {}
        for kind in KINDS:
            est,device,err = infer(kind,values)
            pred[kind]=est
            summary[fold+"_"+kind] = dict(normal_max=float(err),
                median_min_eigenvalue=float(np.median(device[:,0])),median_max_eigenvalue=float(np.median(device[:,-1])))
        p = WORK/("residual_"+fold+".npz")
        save(p,**pred)
        summary[fold+"_sha"] = sha(p)
    write(WORK/"residual.json",dict(code=signed(__file__),inputs=sha(WORK/"data.json"),results=summary))


def report():
    rows = []
    for fold in FOLDS:
        q = block(fold,"validation")
        names = read(WORK/"data.json")["files"][fold+"_validation.npz"]["directions"]
        p = WORK/("residual_"+fold+".npz")
        assert sha(p)==read(WORK/"residual.json")["results"][fold+"_sha"]
        preds = load(p)
        # Add the old baselines under the same comparison; new methods use persistence for h>0.
        for method,est in preds.items():
            for j,name in enumerate(names):
                ix = q["rec"]==j
                ref = bool(q["ref"][ix][0])
                y = q["y"][ix,0]
                x = est[ix]
                error = np.linalg.norm(x-y,axis=1)
                mag = np.linalg.norm(x,axis=1)
                fmag = np.linalg.norm(y,axis=1)
                on = fmag>1.
                eo = np.linalg.norm(x-q["y"][ix,-1],axis=1)
                rows.append(dict(fold=fold,method=method,direction=name,reference=int(ref),
                     n=len(y),rmse_N=""if ref else float(np.sqrt((error**2).mean())),
                     active_N=""if ref or not on.any()else float(np.sqrt((error[on]**2).mean())),
                     held_six_N=""if ref else float(np.sqrt((eo**2).mean())),
                     rate_1N=float(np.mean(mag>1.)),average_N=float(mag.mean())))
    export_csv("mechanical_force.csv",rows)
    print("record table",len(rows))


if __name__=="__main__":
    if sys.argv[1]=="predict":
        run()
    elif sys.argv[1]=="report":
        report()
